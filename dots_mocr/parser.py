#!/usr/bin/env python

import os
import json
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from tqdm import tqdm
from multiprocessing.pool import ThreadPool, Pool
import argparse
from PIL import Image

from dots_mocr.manifest import ManifestWriter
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
from dots_mocr.utils.doc_utils import iter_pdf_pages, pdf_page_count
from dots_mocr.utils.prompts import dict_promptmode_to_prompt
from dots_mocr.utils.layout_utils import post_process_output, draw_layout_on_image, pre_process_bboxes, parse_scene_text_output, post_process_scene_text, draw_scene_text_on_image, format_scene_text_to_markdown
from dots_mocr.utils.svg_utils import extract_svg_from_response, svg_to_png, create_comparison_image
from dots_mocr.utils.format_transformer import layoutjson2md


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
            aggregate=False,
            watermark_llm=False,
            watermark_model_name=None,
            watermark_max_tokens=512,
            watermark_batch_size=8,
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
        # (desc-1/desc-2 at parallel=1).  Override with --describe_num_thread.
        self.describe_num_thread = max(1, describe_num_thread or len(self.describe_model_names))
        self.aggregate = aggregate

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
                raise ValueError("--watermark-llm requires the server backend, not --use_hf")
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

    def _inference_with_vllm(self, image, prompt, prompt_mode, model_name=None, max_completion_tokens=None):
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

    def aggregate_results(self, results, save_dir, filename):
        """
        Combines per-page JSON and Markdown outputs into single consolidated files.
        Designed for LLM consumption: clean structure, page separators, consistent formatting.
        """

        sorted_results = sorted(results, key=lambda x: x.get("page_no", 0))

        # 1. Aggregate JSON: [{"page_no": 0, "cells": [...]}, {"page_no": 1, "cells": [...]}, ...]
        combined_json = []
        for res in sorted_results:
            json_path = res.get("cleaned_info_path") or res.get("layout_info_path")
            if json_path and os.path.exists(json_path):
                with open(json_path, 'r', encoding='utf-8') as f:
                    cells = json.load(f)
                combined_json.append({
                    "page_no": res.get("page_no", 0),
                    "cells": cells
                })

        combined_json_path = os.path.join(save_dir, f"{filename}_combined.json")
        with open(combined_json_path, 'w', encoding='utf-8') as f:
            json.dump(combined_json, f, ensure_ascii=False, indent=2)
        print(f"Saved combined JSON to: {combined_json_path}")

        # 2. Aggregate Markdown: Concatenates _cleaned.md files with clear page separators
        combined_md_path = os.path.join(save_dir, f"{filename}_combined.md")
        with open(combined_md_path, 'w', encoding='utf-8') as out_f:
            for i, res in enumerate(sorted_results):
                # Prefer the cleaned version, fallback to standard md if layout-only mode was used
                md_path = res.get("md_content_cleaned_path") or res.get("md_content_path")
                if md_path and os.path.exists(md_path):
                    with open(md_path, 'r', encoding='utf-8') as in_f:
                        content = in_f.read().strip()
                        if content:
                            out_f.write(f"{content}\n\n---\n\n")
        print(f"Saved combined Markdown to: {combined_md_path}")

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
            response = self._inference_with_vllm(image, prompt, prompt_mode, model_name=model_name)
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
                })

                md_file_path = os.path.join(save_dir, f"{save_name}.md")
                with open(md_file_path, "w", encoding="utf-8") as md_file:
                    md_file.write(cells)
                result.update({
                    'md_content_path': md_file_path
                })
                result.update({
                    'filtered': True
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
                if prompt_mode != "prompt_layout_only_en":  # no text md when detection only
                    md_content = layoutjson2md(origin_image, cells, text_key='text', describe_images=self.describe_images)
                    md_file_path = os.path.join(save_dir, f"{save_name}.md")
                    with open(md_file_path, "w", encoding="utf-8") as md_file:
                        md_file.write(md_content)
                    md_cleaned_path = None
                    if cleaned is not None:
                        md_cleaned_content = layoutjson2md(origin_image, cleaned, text_key='text', describe_images=self.describe_images)
                        md_cleaned_path = os.path.join(save_dir, f"{save_name}_cleaned.md")
                        with open(md_cleaned_path, "w", encoding="utf-8") as md_file:
                            md_file.write(md_cleaned_content)
                    result.update({
                        'md_content_path': md_file_path,
                        'md_content_cleaned_path': md_cleaned_path,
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
            
            # 保存 Markdown
            md_content = format_scene_text_to_markdown(instances) if not failed else response
            md_file_path = os.path.join(save_dir, f"{save_name}.md")
            with open(md_file_path, "w", encoding="utf-8") as f:
                f.write(md_content)
            
            result.update({
                'layout_image_path': image_layout_path,
                'layout_info_path': json_file_path,
                'md_content_path': md_file_path,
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

            # Markdown 直接放原始输出
            md_file_path = os.path.join(save_dir, f"{save_name}.md")
            md_content = f"# Generated SVG Code\n\n```xml\n{response}\n```"
            with open(md_file_path, "w", encoding="utf-8") as f:
                f.write(md_content)

            result.update({
                'layout_info_path': json_file_path,
                'layout_image_path': image_layout_path,
                'md_content_path': md_file_path,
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

            md_content = response
            md_file_path = os.path.join(save_dir, f"{save_name}.md")
            with open(md_file_path, "w", encoding="utf-8") as md_file:
                md_file.write(md_content)
            result.update({
                'layout_info_path': json_file_path,
                'layout_image_path': image_layout_path,
                'md_content_path': md_file_path,
            })

        return result
    
    def parse_image(self, input_path, filename, prompt_mode, save_dir, bbox=None, fitz_preprocess=False, custom_prompt=None, temperature=None):
        origin_image = fetch_image(input_path)
        result = self._parse_single_image(origin_image, prompt_mode, save_dir, filename, source="image", bbox=bbox, fitz_preprocess=fitz_preprocess, custom_prompt=custom_prompt, temperature=temperature)
        result['file_path'] = input_path
        return [result]
        
    def parse_pdf(self, input_path, filename, prompt_mode, save_dir):
        print(f"loading pdf: {input_path}")
        total_pages = pdf_page_count(input_path)
        num_thread = 1 if self.use_hf else max(1, min(total_pages, self.num_thread))
        print(f"Parsing PDF with {total_pages} pages using {num_thread} concurrent page requests...")

        manifest_path = os.path.join(save_dir, "manifest.jsonl")
        run_meta = {
            "input": os.path.abspath(input_path),
            "input_size": os.path.getsize(input_path),
            "input_sha256": _sha256_file(input_path),
            "page_count": total_pages,
            "dpi": self.dpi,
            "prompt_mode": prompt_mode,
            "model_names": list(self.model_names),
            "describe_images": bool(self.describe_images),
            "describe_model_names": list(self.describe_model_names) if self.describe_images else [],
            "max_completion_tokens": self.max_completion_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "raw_output": bool(self.keep_raw_output),
            "watermark_llm": self.watermark_llm,
            "watermark_model": self.watermark_model_name if self.watermark_llm else None,
            "watermark_prompt_version": (
                WATERMARK_PROMPT_VERSION if self.watermark_llm else None
            ),
            "watermark_batch_size": self.watermark_batch_size if self.watermark_llm else None,
        }
        manifest = ManifestWriter(manifest_path, run_meta)
        results = []
        counts = {"ok": 0, "degraded": 0, "error": 0}
        failed_pages = []

        def _process_page(page_idx, image, render_error):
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
                result = self._parse_single_image(
                    origin_image=image,
                    prompt_mode=prompt_mode,
                    save_dir=save_dir,
                    save_name=filename,
                    source="pdf",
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
                    "artifacts": {
                        "json": result.get("layout_info_path"),
                        "cleaned_json": result.get("cleaned_info_path"),
                        "raw": result.get("raw_output_path"),
                        "jpg": result.get("layout_image_path"),
                        "md": result.get("md_content_path"),
                        "md_cleaned": result.get("md_content_cleaned_path"),
                    },
                    "watermark_stats": result.get("watermark_stats"),
                    "watermark_llm": result.get("watermark_llm"),
                    "result": result,
                }
            except Exception as e:
                raw_path = os.path.join(save_dir, f"{filename}_page_{page_idx}.raw.txt")
                return {
                    "page_no": page_idx,
                    "status": "error",
                    "model": model_name,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                    "artifacts": {"raw": raw_path if os.path.exists(raw_path) else None},
                    "error": {"type": type(e).__name__, "message": str(e)[:2000]},
                }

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
                    future = executor.submit(_process_page, page_idx, image, render_error)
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
        
        # Aggregate if requested (only makes sense for multi-page PDFs)
        if self.aggregate and file_ext == '.pdf':
            self.aggregate_results(results, save_dir, filename)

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
        "--model_name", type=str, default="model",
        help=""
    )
    parser.add_argument(
        "--model_names", type=str, default=None,
        help="Comma-separated model names to round-robin pages across (llama-server router mode)."
    )
    parser.add_argument(
        "--temperature", type=float, default=0.1,
        help=""
    )
    parser.add_argument(
        "--top_p", type=float, default=1.0,
        help=""
    )
    parser.add_argument(
        "--dpi", type=int, default=200,
        help=""
    )
    parser.add_argument(
        "--max_completion_tokens", type=int, default=16384,
        help=""
    )
    parser.add_argument(
        "--num_thread", type=int, default=8,
        help="Concurrent page requests (client side). Set this to the total number of "
             "server slots, i.e. the sum of -np across the models/servers you round-robin "
             "over (8 for 2 servers x np=4). This is not a CPU thread count."
    )
    parser.add_argument(
        "--describe_num_thread", type=int, default=None,
        help="Concurrent image-description requests. Default: one per "
             "--describe_model_names entry (2 for desc-1,desc-2 at np=1)."
    )
    parser.add_argument(
        "--no-raw-output", dest="keep_raw_output", action="store_false",
        default=True,
        help="Do not save the raw model response for each page (default: save it)."
    )
    parser.add_argument(
        "--no_fitz_preprocess", action='store_true',
        help="False will use tikz dpi upsample pipeline, good for images which has been render with low dpi, but maybe result in higher computational costs"
    )
    parser.add_argument(
        "--min_pixels", type=int, default=None,
        help=""
    )
    parser.add_argument(
        "--max_pixels", type=int, default=None,
        help=""
    )
    parser.add_argument(
        "--use_hf", type=bool, default=False,
        help=""
    )
    parser.add_argument(
        "--custom_prompt", type=str, default=None,
        help="Custom prompt for free QA mode"
    )
    parser.add_argument(
        "--describe-image", action='store_true', default=False,
        help="Generate text descriptions for images/figures instead of embedding base64 PNGs in markdown."
    )
    parser.add_argument(
        "--describe_model_names", type=str, default=None,
        help="Comma-separated model names for image descriptions (router mode); defaults to --model_names."
    )
    parser.add_argument(
        "--describe_max_tokens", type=int, default=512,
        help="Max tokens for each image description (default: 512)."
    )
    parser.add_argument(
        "--watermark-llm", dest="watermark_llm", action='store_true', default=False,
        help="Ask a small text model to adjudicate only the cells the rule-based "
             "watermark pass could not settle (ambiguous cells, and content cells "
             "where a strong publisher marker remains). Off by default."
    )
    parser.add_argument(
        "--watermark_model_name", type=str, default=None,
        help="Model for --watermark-llm (default: the first --describe_model_names "
             "entry, else the first --model_names entry)."
    )
    parser.add_argument(
        "--watermark_max_tokens", type=int, default=512,
        help="Max tokens for one watermark-adjudication request (default: 512)."
    )
    parser.add_argument(
        "--watermark_batch_size", type=int, default=8,
        help="Cells per watermark-adjudication request (default: 8)."
    )
    parser.add_argument(
        "--aggregate", action='store_true', default=False,
        help="Aggregate all pages into a single JSON and Markdown file (LLM-ready)."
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
        num_thread=args.num_thread,
        dpi=args.dpi,
        output_dir=args.output, 
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        use_hf=args.use_hf,
        describe_images=args.describe_image,
        describe_model_names=args.describe_model_names,
        describe_max_tokens=args.describe_max_tokens,
        describe_num_thread=args.describe_num_thread,
        keep_raw_output=args.keep_raw_output,
        aggregate=args.aggregate,
        watermark_llm=args.watermark_llm,
        watermark_model_name=args.watermark_model_name,
        watermark_max_tokens=args.watermark_max_tokens,
        watermark_batch_size=args.watermark_batch_size,
    )

    fitz_preprocess = not args.no_fitz_preprocess
    if fitz_preprocess:
        print(f"Using fitz preprocess for image input, check the change of the image pixels")
    result = dots_mocr_parser.parse_file(
        args.input_path, 
        prompt_mode=args.prompt,
        bbox=args.bbox,
        fitz_preprocess=fitz_preprocess,
        )
    


if __name__ == "__main__":
    main()
