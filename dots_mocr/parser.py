#!/usr/bin/env python

import os
import json
import hashlib
import secrets
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from tqdm import tqdm
from multiprocessing.pool import ThreadPool, Pool
import argparse
from PIL import Image
import pymupdf

from dots_mocr.manifest import ManifestWriter, load_latest_run
from dots_mocr.model.inference import inference_with_vllm, inference_text_with_vllm
from dots_mocr.watermarks import mark_watermarks, cleaned_cells, count_watermarks
from dots_mocr.watermark_llm import (
    SYSTEM_PROMPT as WATERMARK_SYSTEM_PROMPT,
    PROMPT_VERSION as WATERMARK_PROMPT_VERSION,
    WatermarkLLMClassifier,
    resolve_watermarks,
)
from dots_mocr.utils.consts import image_extensions, MIN_PIXELS, MAX_PIXELS
from dots_mocr.utils.image_utils import get_image_by_fitz_doc, fetch_image, smart_resize
from dots_mocr.utils.doc_utils import iter_pdf_pages, pdf_page_count, fitz_doc_to_image
from dots_mocr.utils.prompts import dict_promptmode_to_prompt
from dots_mocr.utils.layout_utils import post_process_output, draw_layout_on_image, pre_process_bboxes, parse_scene_text_output, post_process_scene_text, draw_scene_text_on_image
from dots_mocr.utils.svg_utils import extract_svg_from_response, svg_to_png, create_comparison_image


def _sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DotsMOCRParser:
    """
    parse image or pdf file
    """
    
    def __init__(self, 
            protocol='http',
            ip='localhost',
            port=8000,
            model_name='model',
            model_names=None,
            temperature=0.1,
            top_p=1.0,
            max_completion_tokens=32768,
            num_thread=8,
            dpi = 200, 
            output_dir="./output", 
            min_pixels=None,
            max_pixels=None,
            use_hf=False,
            describe_images=False,
            describe_model_names=None,
            describe_max_tokens=512,
            describe_num_thread=None,
            keep_raw_output=True,
            watermark_llm=False,
            watermark_model_name=None,
            watermark_max_tokens=512,
            watermark_batch_size=8,
            attempts=2,
            seed=None,
        ):
        self.dpi = dpi

        # default args for vllm server
        self.protocol = protocol
        self.ip = ip
        self.port = port
        if model_names:
            if isinstance(model_names, str):
                model_names = [m.strip() for m in model_names.split(',') if m.strip()]
            self.model_names = list(model_names)
            self.model_name = self.model_names[0]
        else:
            self.model_names = [model_name]
            self.model_name = model_name
        # default args for inference
        self.temperature = temperature
        self.top_p = top_p
        self.max_completion_tokens = max_completion_tokens
        self.num_thread = num_thread
        self.output_dir = output_dir
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.describe_images = describe_images
        self.describe_max_tokens = describe_max_tokens
        self.keep_raw_output = keep_raw_output
        if describe_model_names:
            if isinstance(describe_model_names, str):
                describe_model_names = [m.strip() for m in describe_model_names.split(',') if m.strip()]
            self.describe_model_names = list(describe_model_names)
        else:
            # default: reuse the OCR pool rather than pinning every crop to model #1
            self.describe_model_names = list(self.model_names)
        # Description requests are capped globally (not per page): one in flight per
        # description model by default, which matches the shipped router preset
        # (desc-1/desc-2 at parallel=1).  Override with --describe-num-threads.
        self.describe_num_thread = max(1, describe_num_thread or len(self.describe_model_names))
        self.attempts = max(1, int(attempts))
        self.seed = seed if seed is not None else secrets.randbits(31)

        self.use_hf = use_hf
        if self.use_hf:
            self.num_thread = 1
            self.describe_num_thread = 1
        self._describe_sem = threading.Semaphore(self.describe_num_thread)

        self.watermark_llm = bool(watermark_llm)
        self.watermark_model_name = None
        self.watermark_max_tokens = watermark_max_tokens
        self.watermark_batch_size = max(1, int(watermark_batch_size))
        self._watermark_classifier = None
        if self.watermark_llm:
            if self.use_hf:
                raise ValueError("--watermark-llm requires the server backend, not --use-hf")
            self.watermark_model_name = (
                watermark_model_name
                or (self.describe_model_names[0] if self.describe_model_names else self.model_name)
            )
            self._watermark_classifier = WatermarkLLMClassifier(
                infer=self._inference_text,
                model_name=self.watermark_model_name,
                batch_size=self.watermark_batch_size,
                max_tokens=self.watermark_max_tokens,
            )

        if self.use_hf:
            self._load_hf_model()
            print("use hf model: page concurrency=1, description concurrency=1")
        else:
            print(f"use vllm model: page concurrency={self.num_thread}, "
                  f"description concurrency={self.describe_num_thread}")
            if self.watermark_llm:
                print(f"watermark LLM pass: model={self.watermark_model_name}, "
                      f"batch={self.watermark_batch_size}")
        assert self.min_pixels is None or self.min_pixels >= MIN_PIXELS
        assert self.max_pixels is None or self.max_pixels <= MAX_PIXELS

    def _load_hf_model(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer
        from qwen_vl_utils import process_vision_info

        model_path = "./weights/DotsMOCR"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        self.processor = AutoProcessor.from_pretrained(model_path,  trust_remote_code=True,use_fast=True)
        self.process_vision_info = process_vision_info

    def _inference_with_hf(self, image, prompt):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image
                    },
                    {"type": "text", "text": prompt}
                ]
            }
        ]

        # Preparation for inference
        text = self.processor.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        image_inputs, video_inputs = self.process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        inputs = inputs.to("cuda")

        # Inference: Generation of the output
        generated_ids = self.model.generate(**inputs, max_new_tokens=24000)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        response = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return response

    def _inference_with_vllm(self, image, prompt, prompt_mode, model_name=None, max_completion_tokens=None, seed=None):
        system_prompt = "You are a helpful assistant."
        if prompt_mode != "prompt_general":
            system_prompt = None

        response = inference_with_vllm(
            image,
            prompt, 
            model_name=model_name or self.model_name,
            protocol=self.protocol,
            ip=self.ip,
            port=self.port,
            temperature=self.temperature,
            top_p=self.top_p,
            max_completion_tokens=max_completion_tokens or self.max_completion_tokens,
            system_prompt=system_prompt,
            seed=seed,
        )
        return response

    def _inference_text(self, prompt):
        """Text-only completion for the optional watermark adjudication pass."""
        return inference_text_with_vllm(
            prompt,
            model_name=self.watermark_model_name,
            protocol=self.protocol,
            ip=self.ip,
            port=self.port,
            max_completion_tokens=self.watermark_max_tokens,
            system_prompt=WATERMARK_SYSTEM_PROMPT,
        )

    def get_prompt(self, prompt_mode, bbox=None, origin_image=None, image=None, min_pixels=None, max_pixels=None, custom_prompt=None):
        prompt = dict_promptmode_to_prompt[prompt_mode]
        if prompt_mode == 'prompt_grounding_ocr':
            assert bbox is not None
            bboxes = [bbox]
            bbox = pre_process_bboxes(origin_image, bboxes, input_width=image.width, input_height=image.height, min_pixels=min_pixels, max_pixels=max_pixels)[0]
            prompt = prompt + str(bbox)
        if prompt_mode == 'prompt_image_to_svg':#如果是svg，需要把图片大小作为viewbox传进去
            prompt = prompt.replace("{width}", str(origin_image.width))
            prompt = prompt.replace("{height}", str(origin_image.height))
            print(prompt)
        if prompt_mode == 'prompt_general':
            if custom_prompt:
                prompt = custom_prompt
            else:
                prompt = "Please describe the content of this image."
        return prompt

    def _describe_image_crops(self, origin_image: Image.Image, picture_cells: list) -> None:
        """Concurrently describe picture crops and inject text into cells."""
        names = self.describe_model_names or [self.model_name]

        def _describe_one(item):
            cell, model_name = item
            x1, y1, x2, y2 = [int(c) for c in cell['bbox']]
            crop = origin_image.crop((x1, y1, x2, y2))

            # Resize crop to safe model input dimensions
            crop = fetch_image(crop, min_pixels=self.min_pixels, max_pixels=self.max_pixels)

            prompt = self.get_prompt("prompt_image_description")
            try:
                with self._describe_sem:
                    desc = self._inference_with_vllm(
                        crop, prompt, prompt_mode="prompt_image_description",
                        model_name=model_name,
                        max_completion_tokens=self.describe_max_tokens,
                    )
                cell['text'] = desc.strip() if desc else "[Image]"
            except Exception as e:
                print(f"Failed to describe image crop: {e}")
                cell['text'] = "[Image]"
            return cell

        # One request per description model is in flight at a time; the semaphore
        # enforces that globally across pages, the pool only bounds local threads.
        work = [(cell, names[i % len(names)]) for i, cell in enumerate(picture_cells)]
        workers = 1 if self.use_hf else min(self.describe_num_thread, len(work))
        with ThreadPool(max(1, workers)) as pool:
            pool.map(_describe_one, work)

    # def post_process_results(self, response, prompt_mode, save_dir, save_name, origin_image, image, min_pixels, max_pixels)
    def _parse_single_image(
        self, 
        origin_image, 
        prompt_mode, 
        save_dir, 
        save_name, 
        source="image", 
        page_idx=0, 
        bbox=None,
        fitz_preprocess=False,
        custom_prompt=None,
        temperature=None,
        model_name=None,
        seed=None,
        ):
        min_pixels, max_pixels = self.min_pixels, self.max_pixels
        if prompt_mode == "prompt_grounding_ocr":
            min_pixels = min_pixels or MIN_PIXELS  # preprocess image to the final input
            max_pixels = max_pixels or MAX_PIXELS
        if min_pixels is not None: assert min_pixels >= MIN_PIXELS, f"min_pixels should >= {MIN_PIXELS}"
        if max_pixels is not None: assert max_pixels <= MAX_PIXELS, f"max_pixels should <= {MAX_PIXELS}"

        if source == 'image' and fitz_preprocess:
            image = get_image_by_fitz_doc(origin_image, target_dpi=self.dpi)
            image = fetch_image(image, min_pixels=min_pixels, max_pixels=max_pixels)
        else:
            image = fetch_image(origin_image, min_pixels=min_pixels, max_pixels=max_pixels)
        input_height, input_width = smart_resize(image.height, image.width)
        prompt = self.get_prompt(prompt_mode, bbox, origin_image, image, min_pixels=min_pixels, max_pixels=max_pixels, custom_prompt=custom_prompt)
        
        if temperature != None:
            self.temperature = temperature
        if self.use_hf:
            response = self._inference_with_hf(image, prompt)
        else:
            response = self._inference_with_vllm(
                image, prompt, prompt_mode, model_name=model_name, seed=seed,
            )
        result = {'page_no': page_idx,
            "input_height": input_height,
            "input_width": input_width
        }
        if source == 'pdf':
            save_name = f"{save_name}_page_{page_idx}"

        # Keep the model's exact completion, before any parsing/cleanup.  This
        # is what makes re-parsing or re-rendering possible without inference.
        if self.keep_raw_output:
            raw_output_path = os.path.join(save_dir, f"{save_name}.raw.txt")
            with open(raw_output_path, "w", encoding="utf-8") as raw_file:
                raw_file.write(response if response is not None else "")
            result['raw_output_path'] = raw_output_path

        if prompt_mode in ['prompt_layout_all_en', 'prompt_layout_only_en', 'prompt_grounding_ocr', 'prompt_web_parsing']:
            cells, filtered = post_process_output(
                response, 
                prompt_mode, 
                origin_image, 
                image,
                min_pixels=min_pixels, 
                max_pixels=max_pixels,
                )

            # Inject descriptions for pictures if layout parsing succeeded
            if self.describe_images and not filtered and isinstance(cells, list):
                picture_cells = [c for c in cells if c.get('category') == 'Picture']
                if picture_cells:
                    self._describe_image_crops(origin_image, picture_cells)

            if filtered and prompt_mode != 'prompt_layout_only_en':  # model output json failed, use filtered process
                json_file_path = os.path.join(save_dir, f"{save_name}.json")
                with open(json_file_path, 'w', encoding="utf-8") as w:
                    json.dump(response, w, ensure_ascii=False)

                image_layout_path = os.path.join(save_dir, f"{save_name}.jpg")
                origin_image.save(image_layout_path)
                result.update({
                    'layout_info_path': json_file_path,
                    'layout_image_path': image_layout_path,
                    'filtered': True,
                })
            else:
                try:
                    image_with_layout = draw_layout_on_image(origin_image, cells)
                except Exception as e:
                    print(f"Error drawing layout on image: {e}")
                    image_with_layout = origin_image

                if isinstance(cells, list):
                    cells, _ = mark_watermarks(cells, origin_image.width, origin_image.height)
                    if self.watermark_llm:
                        cells, llm_stats = resolve_watermarks(
                            cells, origin_image.width, origin_image.height,
                            self._watermark_classifier,
                        )
                        result['watermark_llm'] = llm_stats
                    result['watermark_stats'] = count_watermarks(cells)
                    cleaned = cleaned_cells(cells)
                else:
                    cleaned = None

                json_file_path = os.path.join(save_dir, f"{save_name}.json")
                with open(json_file_path, 'w', encoding="utf-8") as w:
                    json.dump(cells, w, ensure_ascii=False)

                cleaned_json_path = None
                if cleaned is not None:
                    cleaned_json_path = os.path.join(save_dir, f"{save_name}_cleaned.json")
                    with open(cleaned_json_path, 'w', encoding="utf-8") as w:
                        json.dump(cleaned, w, ensure_ascii=False)

                image_layout_path = os.path.join(save_dir, f"{save_name}.jpg")
                image_with_layout.save(image_layout_path)
                result.update({
                    'layout_info_path': json_file_path,
                    'cleaned_info_path': cleaned_json_path,
                    'layout_image_path': image_layout_path,
                })

        elif prompt_mode in ['prompt_scene_spotting']:
            instances, failed = post_process_scene_text(response, origin_image, image, min_pixels, max_pixels)
            
            # 绘制可视化（失败则用原图）
            vis_image = origin_image if failed else draw_scene_text_on_image(origin_image, instances) if instances else origin_image
            
            # 保存图片
            image_layout_path = os.path.join(save_dir, f"{save_name}.jpg")
            vis_image.save(image_layout_path)
            
            # 保存 JSON
            json_file_path = os.path.join(save_dir, f"{save_name}.json")
            with open(json_file_path, 'w', encoding="utf-8") as f:
                json.dump(instances if not failed else {"raw": response}, f, ensure_ascii=False, indent=2)
            
            result.update({
                'layout_image_path': image_layout_path,
                'layout_info_path': json_file_path,
                'text_instances': instances if not failed else None,
                'filtered': failed
            })

        elif prompt_mode in ['prompt_image_to_svg']:   ##todo
            svg_content, has_svg = extract_svg_from_response(response)
            
            if has_svg:
                # 转换 SVG 为 PN,保存原图长宽比缩放
                png_path = os.path.join(save_dir, f"{save_name}_rendered.png")
                w, h = origin_image.size
                tw, th = (1024, round(h * 1024 / w)) if w <= h else (round(w * 1024 / h), 1024)
                success, error = svg_to_png(svg_content, png_path, width=w, height=h)
                                
                if success:
                    # 创建对比图：上面原图，下面渲染图
                    rendered_image = Image.open(png_path)
                    comparison_image = create_comparison_image(origin_image, rendered_image)
                    image_layout_path = os.path.join(save_dir, f"{save_name}.jpg")
                    comparison_image.save(image_layout_path)
                else:
                    # SVG 转换失败，保存原图
                    print(f"SVG to PNG failed: {error}")
                    image_layout_path = os.path.join(save_dir, f"{save_name}.jpg")
                    origin_image.save(image_layout_path)        
            else:
                # 没有 SVG，保存原图
                image_layout_path = os.path.join(save_dir, f"{save_name}.jpg")
                origin_image.save(image_layout_path)
            
            # Structured result (raw response is kept separately)
            json_file_path = os.path.join(save_dir, f"{save_name}.json")
            with open(json_file_path, "w", encoding="utf-8") as f:
                json.dump({
                    "prompt_mode": prompt_mode,
                    "has_svg": bool(has_svg),
                    "svg": svg_content if has_svg else None,
                }, f, ensure_ascii=False, indent=2)

            result.update({
                'layout_info_path': json_file_path,
                'layout_image_path': image_layout_path,
            })
        else:
            image_layout_path = os.path.join(save_dir, f"{save_name}.jpg")
            origin_image.save(image_layout_path)

            json_file_path = os.path.join(save_dir, f"{save_name}.json")
            with open(json_file_path, "w", encoding="utf-8") as f:
                json.dump({
                    "prompt_mode": prompt_mode,
                    "text": response,
                }, f, ensure_ascii=False, indent=2)

            result.update({
                'layout_info_path': json_file_path,
                'layout_image_path': image_layout_path,
            })

        return result
    
    def _artifact_name(self, filename, page_idx, source):
        if source == "pdf":
            return f"{filename}_page_{page_idx}"
        return filename

    def _archive_page_artifacts(self, save_dir, artifact_name, attempt):
        """Copy one failed attempt aside before the next one overwrites it."""
        source_dir = save_dir
        dest_dir = os.path.join(
            save_dir, "retries", artifact_name, f"attempt_{attempt}",
        )
        suffixes = (".raw.txt", ".json", "_cleaned.json", ".jpg")
        copied = False
        for suffix in suffixes:
            src = os.path.join(source_dir, f"{artifact_name}{suffix}")
            if not os.path.exists(src):
                continue
            os.makedirs(dest_dir, exist_ok=True)
            shutil.copy2(src, os.path.join(dest_dir, f"attempt_{attempt}{suffix}"))
            copied = True
        return dest_dir if copied else None

    def _parse_single_image_with_retries(
        self,
        origin_image,
        prompt_mode,
        save_dir,
        save_name,
        source="image",
        page_idx=0,
        bbox=None,
        fitz_preprocess=False,
        custom_prompt=None,
        temperature=None,
        model_name=None,
        seed=None,
    ):
        """Run one page, retrying a filtered/degenerated result with a new seed."""
        artifact_name = self._artifact_name(save_name, page_idx, source)
        base_seed = seed if seed is not None else self.seed
        last = None
        for attempt in range(1, self.attempts + 1):
            attempt_seed = base_seed + attempt - 1
            last = self._parse_single_image(
                origin_image=origin_image,
                prompt_mode=prompt_mode,
                save_dir=save_dir,
                save_name=save_name,
                source=source,
                page_idx=page_idx,
                bbox=bbox,
                fitz_preprocess=fitz_preprocess,
                custom_prompt=custom_prompt,
                temperature=temperature,
                model_name=model_name,
                seed=attempt_seed,
            )
            last["attempts"] = attempt
            if not last.get("filtered"):
                return last
            self._archive_page_artifacts(save_dir, artifact_name, attempt)
            if attempt < self.attempts:
                print(
                    f"Page {page_idx}: filtered result, retrying "
                    f"({attempt + 1}/{self.attempts}, seed {attempt_seed + 1})",
                    flush=True,
                )
        return last

    def _run_meta(self, input_path, page_count, prompt_mode):
        input_path = os.path.abspath(input_path)
        ext = os.path.splitext(input_path)[1].lower()
        return {
            "input": input_path,
            "input_type": "pdf" if ext == ".pdf" else "image",
            "input_size": os.path.getsize(input_path),
            "input_sha256": _sha256_file(input_path),
            "page_count": page_count,
            "dpi": self.dpi,
            "prompt_mode": prompt_mode,
            "model_names": list(self.model_names),
            "describe_images": bool(self.describe_images),
            "describe_model_names": list(self.describe_model_names) if self.describe_images else [],
            "describe_max_tokens": self.describe_max_tokens,
            "describe_num_thread": self.describe_num_thread,
            "max_completion_tokens": self.max_completion_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "raw_output": bool(self.keep_raw_output),
            "watermark_llm": self.watermark_llm,
            "watermark_model": self.watermark_model_name if self.watermark_llm else None,
            "watermark_prompt_version": (
                WATERMARK_PROMPT_VERSION if self.watermark_llm else None
            ),
            "watermark_max_tokens": self.watermark_max_tokens if self.watermark_llm else None,
            "watermark_batch_size": self.watermark_batch_size if self.watermark_llm else None,
            "attempts": self.attempts,
            "seed": self.seed,
            "min_pixels": self.min_pixels,
            "max_pixels": self.max_pixels,
        }

    def parse_image(self, input_path, filename, prompt_mode, save_dir, bbox=None, fitz_preprocess=False, custom_prompt=None, temperature=None):
        os.makedirs(save_dir, exist_ok=True)
        manifest_path = os.path.join(save_dir, "manifest.jsonl")
        manifest = ManifestWriter(
            manifest_path,
            self._run_meta(input_path, 1, prompt_mode),
        )
        started = time.perf_counter()
        try:
            origin_image = fetch_image(input_path)
            result = self._parse_single_image_with_retries(
                origin_image, prompt_mode, save_dir, filename, source="image",
                bbox=bbox, fitz_preprocess=fitz_preprocess,
                custom_prompt=custom_prompt, temperature=temperature,
            )
            result['file_path'] = input_path
            status = "degraded" if result.get("filtered") else "ok"
            manifest.page({
                "page_no": 0,
                "status": status,
                "model": self.model_name,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                "input_width": result.get("input_width"),
                "input_height": result.get("input_height"),
                "filtered": bool(result.get("filtered")),
                "attempts": result.get("attempts"),
                "artifacts": {
                    "json": result.get("layout_info_path"),
                    "cleaned_json": result.get("cleaned_info_path"),
                    "raw": result.get("raw_output_path"),
                    "jpg": result.get("layout_image_path"),
                },
                "watermark_stats": result.get("watermark_stats"),
                "watermark_llm": result.get("watermark_llm"),
            })
            manifest.close(status="complete")
            return [result]
        except Exception as e:
            manifest.page({
                "page_no": 0,
                "status": "error",
                "model": self.model_name,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                "error": {"type": type(e).__name__, "message": str(e)[:2000]},
            })
            manifest.close(
                status="failed",
                error={"type": type(e).__name__, "message": str(e)[:2000]},
            )
            raise

    def _process_page(self, page_idx, image, render_error, prompt_mode, save_dir, filename, source="pdf"):
        started = time.perf_counter()
        model_name = self.model_names[page_idx % len(self.model_names)]
        if render_error is not None:
            return {
                "page_no": page_idx,
                "status": "error",
                "model": model_name,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                "error": {"type": "PageRenderError", "message": str(render_error)[:2000]},
            }
        try:
            result = self._parse_single_image_with_retries(
                origin_image=image,
                prompt_mode=prompt_mode,
                save_dir=save_dir,
                save_name=filename,
                source=source,
                page_idx=page_idx,
                model_name=model_name,
            )
            status = "degraded" if result.get("filtered") else "ok"
            return {
                "page_no": page_idx,
                "status": status,
                "model": model_name,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                "input_width": result.get("input_width"),
                "input_height": result.get("input_height"),
                "filtered": bool(result.get("filtered")),
                "attempts": result.get("attempts"),
                "artifacts": {
                    "json": result.get("layout_info_path"),
                    "cleaned_json": result.get("cleaned_info_path"),
                    "raw": result.get("raw_output_path"),
                    "jpg": result.get("layout_image_path"),
                },
                "watermark_stats": result.get("watermark_stats"),
                "watermark_llm": result.get("watermark_llm"),
                "result": result,
            }
        except Exception as e:
            raw_path = os.path.join(
                save_dir,
                f"{self._artifact_name(filename, page_idx, source)}.raw.txt",
            )
            return {
                "page_no": page_idx,
                "status": "error",
                "model": model_name,
                "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                "artifacts": {"raw": raw_path if os.path.exists(raw_path) else None},
                "error": {"type": type(e).__name__, "message": str(e)[:2000]},
            }

    def retry_pages(self, doc_dir, pages, input_path=None, prompt_mode=None):
        """Re-run selected pages and append a complete new run revision.

        The new run copies the untouched page records forward and replaces only
        the selected pages, so the renderer's "latest run is complete" invariant
        still holds.
        """
        run, page_records, _, manifest_path = load_latest_run(doc_dir)
        pages = sorted(set(int(page) for page in pages))
        if not pages:
            return {"retry_run": None, "selected": [], "records": {}, "ok": [], "degraded": [], "error": []}

        old_page_numbers = {rec["page_no"] for rec in page_records}
        missing = [page for page in pages if page not in old_page_numbers]
        if missing:
            raise ValueError(f"pages not present in the latest run: {missing}")

        input_path = os.path.abspath(input_path or run.get("input") or "")
        if not os.path.isfile(input_path):
            raise FileNotFoundError(f"source document not found: {input_path!r}")
        prompt_mode = prompt_mode or run.get("prompt_mode")
        ext = os.path.splitext(input_path)[1].lower()
        is_image = ext != ".pdf"
        if is_image and pages != [0]:
            raise ValueError("single-image runs only have page 0")
        filename = os.path.splitext(os.path.basename(input_path))[0]
        old_filename = os.path.splitext(os.path.basename(run.get("input") or ""))[0]
        save_dir = doc_dir

        # Keep the previous failed artifacts for audit before the retry
        # overwrites the canonical page files.
        for page_no in pages:
            self._archive_page_artifacts(
                save_dir,
                self._artifact_name(old_filename, page_no, "image" if is_image else "pdf"),
                0,
            )

        run_meta = {
            k: v for k, v in run.items()
            if k not in {
                "type", "v", "run_id", "started_at", "finished_at",
                "retry_of", "retry_attempt", "retried_pages",
            }
        }
        run_meta.update({
            "input": input_path,
            "input_type": "image" if is_image else "pdf",
            "input_size": os.path.getsize(input_path),
            "input_sha256": _sha256_file(input_path),
            "prompt_mode": prompt_mode,
            "dpi": self.dpi,
            "model_names": list(self.model_names),
            "describe_images": bool(self.describe_images),
            "describe_model_names": list(self.describe_model_names) if self.describe_images else [],
            "describe_max_tokens": self.describe_max_tokens,
            "describe_num_thread": self.describe_num_thread,
            "max_completion_tokens": self.max_completion_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "raw_output": bool(self.keep_raw_output),
            "watermark_llm": bool(self.watermark_llm),
            "watermark_model": self.watermark_model_name if self.watermark_llm else None,
            "watermark_prompt_version": (
                WATERMARK_PROMPT_VERSION if self.watermark_llm else None
            ),
            "watermark_max_tokens": self.watermark_max_tokens if self.watermark_llm else None,
            "watermark_batch_size": self.watermark_batch_size if self.watermark_llm else None,
            "attempts": self.attempts,
            "seed": self.seed,
            "min_pixels": self.min_pixels,
            "max_pixels": self.max_pixels,
            "retry_of": run.get("run_id"),
            "retry_attempt": int(run.get("retry_attempt", 0)) + 1,
            "retried_pages": pages,
        })
        manifest = ManifestWriter(manifest_path, run_meta)

        if is_image:
            image = fetch_image(input_path)
            records = {0: self._process_page(0, image, None, prompt_mode, save_dir, filename, "image")}
        else:
            def _process_one(page_no):
                try:
                    with pymupdf.open(input_path) as doc:
                        image = fitz_doc_to_image(doc[page_no], target_dpi=self.dpi)
                    if image is None:
                        return self._process_page(
                            page_no, None, "source page could not be rendered",
                            prompt_mode, save_dir, filename, "pdf",
                        )
                    return self._process_page(
                        page_no, image, None, prompt_mode, save_dir, filename, "pdf",
                    )
                except Exception as exc:
                    return self._process_page(
                        page_no, None, exc, prompt_mode, save_dir, filename, "pdf",
                    )

            workers = 1 if self.use_hf else min(self.num_thread, len(pages))
            with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
                records = dict(zip(pages, executor.map(_process_one, pages)))

        for rec in page_records:
            page_no = rec["page_no"]
            if page_no in records:
                record = {k: v for k, v in records[page_no].items() if k != "result"}
            else:
                record = {
                    k: v for k, v in rec.items()
                    if k not in {"type", "v", "run_id"}
                }
            manifest.page(record)

        any_error = any(
            (records.get(rec["page_no"]) or rec).get("status") == "error"
            for rec in page_records
        )
        manifest.close(status="complete_with_errors" if any_error else "complete")

        selected_records = {}
        for page_no in pages:
            record = {k: v for k, v in records[page_no].items() if k != "result"}
            selected_records[page_no] = record
        return {
            "retry_run": manifest.run_id,
            "selected": pages,
            "records": selected_records,
            "ok": [n for n, rec in selected_records.items() if rec.get("status") == "ok"],
            "degraded": [n for n, rec in selected_records.items() if rec.get("status") == "degraded"],
            "error": [n for n, rec in selected_records.items() if rec.get("status") == "error"],
        }

    def parse_pdf(self, input_path, filename, prompt_mode, save_dir):
        print(f"loading pdf: {input_path}")
        total_pages = pdf_page_count(input_path)
        num_thread = 1 if self.use_hf else max(1, min(total_pages, self.num_thread))
        print(f"Parsing PDF with {total_pages} pages using {num_thread} concurrent page requests...")

        manifest_path = os.path.join(save_dir, "manifest.jsonl")
        manifest = ManifestWriter(
            manifest_path,
            self._run_meta(input_path, total_pages, prompt_mode),
        )
        results = []
        counts = {"ok": 0, "degraded": 0, "error": 0}
        failed_pages = []

        # Keep only a small window of rendered pages alive.  Rendering happens
        # in the main thread as the window is refilled; workers own the images
        # that are already submitted.
        window = max(num_thread + 4, 4)
        pages = iter_pdf_pages(input_path, dpi=self.dpi)
        executor = ThreadPoolExecutor(max_workers=num_thread)
        pending = {}
        interrupted = False
        try:
            def _fill_window():
                while len(pending) < window:
                    try:
                        page_idx, image, render_error = next(pages)
                    except StopIteration:
                        return
                    future = executor.submit(self._process_page, page_idx, image, render_error, prompt_mode, save_dir, filename, "pdf")
                    pending[future] = page_idx

            _fill_window()
            with tqdm(total=total_pages, desc="Processing PDF pages") as pbar:
                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        pending.pop(future, None)
                        record = future.result()
                        status = record.get("status", "error")
                        counts[status] = counts.get(status, 0) + 1
                        if status == "error":
                            failed_pages.append(record["page_no"])
                        else:
                            results.append(record["result"])
                        # The full result dict belongs to the per-page JSONL;
                        # the manifest gets paths and status only.
                        manifest.page({k: v for k, v in record.items() if k != "result"})
                        pbar.update(1)
                    _fill_window()
        except KeyboardInterrupt:
            interrupted = True
            raise
        except Exception as e:
            manifest.close(
                status="failed",
                error={"type": type(e).__name__, "message": str(e)[:2000]},
            )
            raise
        finally:
            pages.close()
            executor.shutdown(wait=True)
            if interrupted:
                manifest.close(status="interrupted")
            else:
                manifest.close(status="complete_with_errors" if failed_pages else "complete")

        results.sort(key=lambda x: x.get("page_no", 0))
        for result in results:
            result["file_path"] = input_path

        print(
            f"Manifest: {total_pages} pages "
            f"({counts.get('ok', 0)} ok, {counts.get('degraded', 0)} degraded, "
            f"{counts.get('error', 0)} failed) -> {manifest_path}"
        )
        if failed_pages:
            print(f"Failed pages: {sorted(failed_pages)}")
        return results

    def parse_file(self, 
        input_path, 
        output_dir="", 
        prompt_mode="prompt_layout_all_en",
        bbox=None,
        fitz_preprocess=False,
        custom_prompt=None
        ):
        output_dir = output_dir or self.output_dir
        output_dir = os.path.abspath(output_dir)
        filename, file_ext = os.path.splitext(os.path.basename(input_path))
        save_dir = os.path.join(output_dir, filename)
        os.makedirs(save_dir, exist_ok=True)

        if file_ext == '.pdf':
            results = self.parse_pdf(input_path, filename, prompt_mode, save_dir)
        elif file_ext in image_extensions:
            results = self.parse_image(input_path, filename, prompt_mode, save_dir, bbox=bbox, fitz_preprocess=fitz_preprocess, custom_prompt=custom_prompt)
        else:
            raise ValueError(f"file extension {file_ext} not supported, supported extensions are {image_extensions} and pdf")
        
        print(f"Parsing finished, results saving to {save_dir}")
        return results



def main():
    prompts = list(dict_promptmode_to_prompt.keys())
    parser = argparse.ArgumentParser(
        description="dots.mocr Multimodal OCR: Parse Anything from Documents",
    )
    
    parser.add_argument(
        "input_path", type=str,
        help="Input PDF/image file path"
    )
    
    parser.add_argument(
        "--output", type=str, default="./output",
        help="Output directory (default: ./output)"
    )
    
    parser.add_argument(
        "--prompt", choices=prompts, type=str, default="prompt_layout_all_en",
        help="prompt to query the model, different prompts for different tasks"
    )
    parser.add_argument(
        '--bbox', 
        type=int, 
        nargs=4, 
        metavar=('x1', 'y1', 'x2', 'y2'),
        help='should give this argument if you want to prompt_grounding_ocr'
    )
    parser.add_argument(
        "--protocol", type=str, choices=['http', 'https'], default="http",
        help=""
    )
    parser.add_argument(
        "--ip", type=str, default="localhost",
        help=""
    )
    parser.add_argument(
        "--port", type=int, default=8000,
        help=""
    )
    parser.add_argument(
        "--model-name", type=str, default="model",
        help=""
    )
    parser.add_argument(
        "--model-names", type=str, default=None,
        help="Comma-separated model names to round-robin pages across (llama-server router mode)."
    )
    parser.add_argument(
        "--temperature", type=float, default=0.1,
        help=""
    )
    parser.add_argument(
        "--top-p", type=float, default=1.0,
        help=""
    )
    parser.add_argument(
        "--dpi", type=int, default=200,
        help=""
    )
    parser.add_argument(
        "--max-completion-tokens", type=int, default=16384,
        help=""
    )
    parser.add_argument(
        "--num-threads", type=int, default=8,
        help="Concurrent page requests (client side). Set this to the total number of "
             "server slots, i.e. the sum of -np across the models/servers you round-robin "
             "over (8 for 2 servers x np=4). This is not a CPU thread count."
    )
    parser.add_argument(
        "--describe-num-threads", type=int, default=None,
        help="Concurrent image-description requests. Default: one per "
             "--describe-model-names entry (2 for desc-1,desc-2 at np=1)."
    )
    parser.add_argument(
        "--attempts", type=int, default=2,
        help="Attempts per page before marking it degraded (default: 2). "
             "Each retry uses the next seed."
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Base sampling seed. Default: a random seed recorded in the manifest."
    )
    parser.add_argument(
        "--no-raw-output", dest="keep_raw_output", action="store_false",
        default=True,
        help="Do not save the raw model response for each page (default: save it)."
    )
    parser.add_argument(
        "--no-fitz-preprocess", action='store_true',
        help="Disable the PyMuPDF DPI-upsample pass for image inputs."
    )
    parser.add_argument(
        "--min-pixels", type=int, default=None,
        help=""
    )
    parser.add_argument(
        "--max-pixels", type=int, default=None,
        help=""
    )
    parser.add_argument(
        "--use-hf", action='store_true', default=False,
        help="Use the Transformers backend instead of the OpenAI-compatible server."
    )
    parser.add_argument(
        "--custom-prompt", type=str, default=None,
        help="Custom prompt for free QA mode"
    )
    parser.add_argument(
        "--describe-images", action='store_true', default=False,
        help="Generate text descriptions for picture cells instead of leaving them "
             "as images for the renderer."
    )
    parser.add_argument(
        "--describe-model-names", type=str, default=None,
        help="Comma-separated model names for image descriptions (router mode); defaults to --model-names."
    )
    parser.add_argument(
        "--describe-max-tokens", type=int, default=512,
        help="Max tokens for each image description (default: 512)."
    )
    parser.add_argument(
        "--watermark-llm", dest="watermark_llm", action='store_true', default=False,
        help="Ask a small text model to adjudicate only the cells the rule-based "
             "watermark pass could not settle (ambiguous cells, and content cells "
             "where a strong publisher marker remains). Off by default."
    )
    parser.add_argument(
        "--watermark-model-name", type=str, default=None,
        help="Model for --watermark-llm (default: the first --describe-model-names "
             "entry, else the first --model-names entry)."
    )
    parser.add_argument(
        "--watermark-max-tokens", type=int, default=512,
        help="Max tokens for one watermark-adjudication request (default: 512)."
    )
    parser.add_argument(
        "--watermark-batch-size", type=int, default=8,
        help="Cells per watermark-adjudication request (default: 8)."
    )
    args = parser.parse_args()

    dots_mocr_parser = DotsMOCRParser(
        protocol=args.protocol,
        ip=args.ip,
        port=args.port,
        model_name=args.model_name,
        model_names=args.model_names,
        temperature=args.temperature,
        top_p=args.top_p,
        max_completion_tokens=args.max_completion_tokens,
        num_thread=args.num_threads,
        dpi=args.dpi,
        output_dir=args.output, 
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        use_hf=args.use_hf,
        describe_images=args.describe_images,
        describe_model_names=args.describe_model_names,
        describe_max_tokens=args.describe_max_tokens,
        describe_num_thread=args.describe_num_threads,
        attempts=args.attempts,
        seed=args.seed,
        keep_raw_output=args.keep_raw_output,
        watermark_llm=args.watermark_llm,
        watermark_model_name=args.watermark_model_name,
        watermark_max_tokens=args.watermark_max_tokens,
        watermark_batch_size=args.watermark_batch_size,
    )

    fitz_preprocess = not args.no_fitz_preprocess
    if fitz_preprocess:
        print("Using PyMuPDF preprocess for image input, check the change of the image pixels")
    result = dots_mocr_parser.parse_file(
        args.input_path, 
        prompt_mode=args.prompt,
        bbox=args.bbox,
        fitz_preprocess=fitz_preprocess,
        )
    


if __name__ == "__main__":
    main()
