<div align="left">

<h1 align="left">
dots.mocr
</h1>



<div align="left">
  <a href="https://dotsocr.xiaohongshu.com" target="_blank" rel="noopener noreferrer"><strong>🖥️ Live Demo</strong></a> |
  <a href="https://arxiv.org/abs/2603.13032v1" target="_blank" rel="noopener noreferrer"><strong>📄 arXiv</strong></a> |
  <a href="assets/wechat.jpg" target="_blank" rel="noopener noreferrer"><strong>💬 WeChat</strong></a> |
  <a href="https://www.xiaohongshu.com/user/profile/683ffe42000000001d021a4c" target="_blank" rel="noopener noreferrer"><strong>📕 rednote</strong></a> |
  <a href="https://x.com/rednotehilab" target="_blank" rel="noopener noreferrer"><strong>🐦 X</strong></a>
</div>

</div>



## Introduction

Designed for comprehensive parsing, **dots.mocr** seamlessly recognizes both diverse human scripts and structured graphical content. Its core capabilities encompass grounding, recognition, semantic understanding, and interactive dialogue.

## News
* ```2026.3.19 ``` 🚀 We present [dots.mocr](https://huggingface.co/rednote-hilab/dots.mocr). Beyond achieving state-of-the-art (SOTA) performance in standard multilingual document parsing among models of comparable size, **dots.mocr** excels at converting structured graphics (e.g., charts, UI layouts, scientific figures and etc.) directly into SVG code. Additionally, the model retains comparable performance in general vision tasks to Qwen3-VL-4B. Simultaneously, we are releasing [dots.mocr-svg](https://huggingface.co/rednote-hilab/dots.mocr-svg), a variant specifically optimized for robust image-to-SVG parsing tasks. More information can be found [in the paper](https://arxiv.org/abs/2603.13032v1).


## Evaluation

### 1. Document Parsing

#### 1.1 Elo Score of different bench between latest models

<table>
  <thead>
    <tr>
      <th>models</th>
      <th>olmOCR-Bench</th>
      <th>OmniDocBench (v1.5)</th>
      <th>XDocParse</th>
      <th>Average</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>MonkeyOCR-pro-3B</td>
      <td>895.0</td>
      <td>811.3</td>
      <td>637.1</td>
      <td>781.1</td>
    </tr>
    <tr>
      <td>GLM-OCR</td>
      <td>884.2</td>
      <td>972.6</td>
      <td>820.7</td>
      <td>892.5</td>
    </tr>
    <tr>
      <td>PaddleOCR-VL-1.5</td>
      <td>897.3</td>
      <td>997.9</td>
      <td>866.4</td>
      <td>920.5</td>
    </tr>
    <tr>
      <td>HuanyuanOCR</td>
      <td>997.6</td>
      <td>1003.9</td>
      <td>951.1</td>
      <td>984.2</td>
    </tr>
    <tr>
      <td>dots.ocr</td>
      <td>1041.1</td>
      <td>1027.2</td>
      <td>1190.3</td>
      <td>1086.2</td>
    </tr>
    <!-- Highlighting dots.mocr row with bold tags -->
    <tr>
      <td><strong>dots.mocr</strong></td>
      <td><strong>1104.4</strong></td>
      <td><strong>1059.0</strong></td>
      <td><strong>1210.7</strong></td>
      <td><strong>1124.7</strong></td>
    </tr>
    <tr>
      <td>Gemini 3 Pro</td>
      <td>1180.4</td>
      <td>1128.0</td>
      <td>1323.7</td>
      <td>1210.7</td>
    </tr>
  </tbody>
</table>


> **Notes:**
> - Results for Gemini 3 Pro, PaddleOCR-VL-1.5, and GLM-OCR were obtained via APIs, while HuanyuanOCR results were generated using local inference.
> - The Elo score evaluation was conducted using Gemini 3 Flash. The prompt can be found at: [Elo Score Prompt](tools/elo_score_prompt.py). These results are consistent with the findings on [ocrarena](https://www.ocrarena.ai/battle).


#### 1.2 olmOCR-bench
<table>
    <thead>
        <tr>
            <th>Model</th>
            <th>ArXiv</th>
            <th>Old scans math</th>
            <th>Tables</th>
            <th>Old scans</th>
            <th>Headers & footers</th>
            <th>Multi column</th>
            <th>Long tiny text</th>
            <th>Base</th>
            <th>Overall</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>Mistral OCR API</td>
            <td>77.2</td>
            <td>67.5</td>
            <td>60.6</td>
            <td>29.3</td>
            <td>93.6</td>
            <td>71.3</td>
            <td>77.1</td>
            <td>99.4</td>
            <td>72.0±1.1</td>
        </tr>
        <tr>
            <td>Marker 1.10.1</td>
            <td>83.8</td>
            <td>66.8</td>
            <td>72.9</td>
            <td>33.5</td>
            <td>86.6</td>
            <td>80.0</td>
            <td>85.7</td>
            <td>99.3</td>
            <td>76.1±1.1</td>
        </tr>
        <tr>
            <td>MinerU 2.5.4*</td>
            <td>76.6</td>
            <td>54.6</td>
            <td>84.9</td>
            <td>33.7</td>
            <td>96.6</td>
            <td>78.2</td>
            <td>83.5</td>
            <td>93.7</td>
            <td>75.2±1.1</td>
        </tr>
        <tr>
            <td>DeepSeek-OCR</td>
            <td>77.2</td>
            <td>73.6</td>
            <td>80.2</td>
            <td>33.3</td>
            <td>96.1</td>
            <td>66.4</td>
            <td>79.4</td>
            <td>99.8</td>
            <td>75.7±1.0</td>
        </tr>
        <tr>
            <td>Nanonets-OCR2-3B</td>
            <td>75.4</td>
            <td>46.1</td>
            <td>86.8</td>
            <td>40.9</td>
            <td>32.1</td>
            <td>81.9</td>
            <td>93.0</td>
            <td>99.6</td>
            <td>69.5±1.1</td>
        </tr>
        <tr>
            <td>PaddleOCR-VL*</td>
            <td>85.7</td>
            <td>71.0</td>
            <td>84.1</td>
            <td>37.8</td>
            <td>97.0</td>
            <td>79.9</td>
            <td>85.7</td>
            <td>98.5</td>
            <td>80.0±1.0</td>
        </tr>
        <tr>
            <td>Infinity-Parser 7B*</td>
            <td>84.4</td>
            <td>83.8</td>
            <td>85.0</td>
            <td>47.9</td>
            <td>88.7</td>
            <td>84.2</td>
            <td>86.4</td>
            <td>99.8</td>
            <td>82.5±?</td>
        </tr>
        <tr>
            <td>olmOCR v0.4.0</td>
            <td>83.0</td>
            <td>82.3</td>
            <td>84.9</td>
            <td>47.7</td>
            <td>96.1</td>
            <td>83.7</td>
            <td>81.9</td>
            <td>99.7</td>
            <td>82.4±1.1</td>
        </tr>
        <tr>
            <td>Chandra OCR 0.1.0*</td>
            <td>82.2</td>
            <td>80.3</td>
            <td>88.0</td>
            <td>50.4</td>
            <td>90.8</td>
            <td>81.2</td>
            <td>92.3</td>
            <td>99.9</td>
            <td>83.1±0.9</td>
        </tr>
        <tr>
            <td>dots.ocr</td>
            <td>82.1</td>
            <td>64.2</td>
            <td>88.3</td>
            <td>40.9</td>
            <td>94.1</td>
            <td>82.4</td>
            <td>81.2</td>
            <td>99.5</td>
            <td>79.1±1.0</td>
        </tr>
        <tr>
            <td><strong>dots.mocr</strong></td>
            <td><strong>85.9</strong></td>
            <td><strong>85.5</strong></td>
            <td><strong>90.7</strong></td>
            <td>48.2</td>
            <td>94.0</td>
            <td><strong>85.3</strong></td>
            <td>81.6</td>
            <td>99.7</td>
            <td><strong>83.9±0.9</strong></td>
        </tr>
    </tbody>
</table>


> **Note:**
> - The metrics are from [olmocr](https://github.com/allenai/olmocr), and our own internal evaluations.
> - We delete the Page-header and Page-footer cells in the result markdown.


#### 1.3 Other Benchmarks

<table>
  <thead>
    <tr>
      <th>Model Type</th>
      <th>Methods</th>
      <th>Size</th>
      <th>OmniDocBench(v1.5)<br>TextEdit↓</th>
      <th>OmniDocBench(v1.5)<br>Read OrderEdit↓</th>
      <th>pdf-parse-bench</th>
    </tr>
  </thead>
  <tbody>
    <!-- GeneralVLMs Group (Reversed Order, 3 rows) -->
    <tr>
      <td rowspan="3"><strong>GeneralVLMs</strong></td>
      <td>Gemini-2.5 Pro</td>
      <td>-</td>
      <td>0.075</td>
      <td>0.097</td>
      <td>9.06</td>
    </tr>
    <tr>
      <td>Qwen3-VL-235B-A22B-Instruct</td>
      <td>235B</td>
      <td>0.069</td>
      <td>0.068</td>
      <td><strong>9.71</strong></td>
    </tr>
    <tr>
      <td>gemini3pro</td>
      <td>-</td>
      <td>0.066</td>
      <td>0.079</td>
      <td>9.68</td>
    </tr>
    <!-- SpecializedVLMs Group (Reversed Order, 12 rows) -->
    <tr>
      <td rowspan="12"><strong>SpecializedVLMs</strong></td>
      <td>Mistral OCR</td>
      <td>-</td>
      <td>0.164</td>
      <td>0.144</td>
      <td>8.84</td>
    </tr>
    <tr>
      <td>Deepseek-OCR</td>
      <td>3B</td>
      <td>0.073</td>
      <td>0.086</td>
      <td>8.26</td>
    </tr>
    <tr>
      <td>MonkeyOCR-3B</td>
      <td>3B</td>
      <td>0.075</td>
      <td>0.129</td>
      <td>9.27</td>
    </tr>
    <tr>
      <td>OCRVerse</td>
      <td>4B</td>
      <td>0.058</td>
      <td>0.071</td>
      <td>--</td>
    </tr>
    <tr>
      <td>MonkeyOCR-pro-3B</td>
      <td>3B</td>
      <td>0.075</td>
      <td>0.128</td>
      <td>-</td>
    </tr>
    <tr>
      <td>MinerU2.5</td>
      <td>1.2B</td>
      <td>0.047</td>
      <td>0.044</td>
      <td>-</td>
    </tr>
    <tr>
      <td>PaddleOCR-VL</td>
      <td>0.9B</td>
      <td>0.035</td>
      <td>0.043</td>
      <td>9.51</td>
    </tr>
    <tr>
      <td>HunyuanOCR</td>
      <td>0.9B</td>
      <td>0.042</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>PaddleOCR-VL1.5</td>
      <td>0.9B</td>
      <td>0.035</td>
      <td>0.042</td>
      <td>-</td>
    </tr>
    <tr>
      <td>GLMOCR</td>
      <td>0.9B</td>
      <td>0.04</td>
      <td>0.043</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dots.ocr</td>
      <td>3B</td>
      <td>0.048</td>
      <td>0.053</td>
      <td>9.29</td>
    </tr>
    <tr>
      <td><u><strong>dots.mocr</strong></u></td>
      <td>3B</td>
      <td><strong>0.031</strong></td>
      <td><strong>0.029</strong></td>
      <td>9.54</td>
    </tr>
  </tbody>
</table>

> **Note:**
> - Metrics are sourced from [OmniDocBench](https://github.com/opendatalab/OmniDocBench) and other model publications. [pdf-parse-bench](https://github.com/phorn1/pdf-parse-bench) results are reproduced by Qwen3-VL-235B-A22B-Instruct.
> - Formula and Table metrics for OmniDocBench1.5 are omitted due to their high sensitivity to detection and matching protocols.


### 2. Structured Graphics Parsing
Visual languages (e.g., charts, graphics, chemical formulas, logos) encapsulate dense human knowledge. **dots.mocr** unifies the interpretation of these elements by parsing them directly into **SVG code**.

<table>
  <thead>
    <tr>
      <th rowspan="2" style="text-align: left;">Methods</th>
      <th colspan="3">Unisvg</th>
      <th rowspan="2">Chartmimic</th>
      <th rowspan="2">Design2Code</th>
      <th rowspan="2">Genexam</th>
      <th rowspan="2">SciGen</th>
      <th rowspan="2">ChemDraw</th>
    </tr>
    <tr>
      <th>Low-Level</th>
      <th>High-Level</th>
      <th>Score</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="text-align: left;">OCRVerse</td>
      <td>0.632</td>
      <td>0.852</td>
      <td>0.763</td>
      <td>0.799</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>0.881</td>
    </tr>
    <tr>
      <td style="text-align: left;">Gemini 3 Pro</td>
      <td>0.563</td>
      <td>0.850</td>
      <td>0.735</td>
      <td>0.788</td>
      <td>0.760</td>
      <td>0.756</td>
      <td>0.783</td>
      <td>0.839</td>
    </tr>
    <tr>
      <td style="text-align: left;">dots.mocr</td>
      <td>0.850</td>
      <td>0.923</td>
      <td>0.894</td>
      <td>0.772</td>
      <td>0.801</td>
      <td>0.664</td>
      <td>0.660</td>
      <td>0.790</td>
    </tr>
    <tr>
      <td style="text-align: left;"><strong>dots.mocr-svg</strong></td>
      <td><strong>0.860</strong></td>
      <td><strong>0.931</strong></td>
      <td><strong>0.902</strong></td>
      <td><strong>0.905</strong></td>
      <td><strong>0.834</strong></td>
      <td><strong>0.8</strong></td>
      <td><strong>0.797</strong></td>
      <td><strong>0.901</strong></td>
    </tr>
  </tbody>
</table>


> **Note:**
> - We use the ISVGEN metric from [UniSVG](https://ryanlijinke.github.io/) to evaluate the parsing result. For benchmarks that do not natively support image parsing, we use the original images as input, and calculate the ISVGEN score between the rendered output and the original image.
> - [OCRVerse](https://github.com/DocTron-hub/OCRVerse) results are derived from various code formats (e.g., SVG, Python), whereas results for Gemini 3 Pro and dots.mocr are based specifically on SVG code.
> - Due to the capacity constraints of a 3B-parameter VLM, dots.mocr may not excel in all tasks yet like svg. To complement this, we are simultaneously releasing dots.mocr-svg. We plan to further address these limitations in future updates.


### 3. General Vision Tasks

<table>
    <thead>
        <tr>
            <th>Model</th>
            <th>CharXiv_descriptive</th>
            <th>CharXiv_reasoning</th>
            <th>OCR_Reasoning</th>
            <th>infovqa</th>
            <th>docvqa</th>
            <th>ChartQA</th>
            <th>OCRBench</th>
            <th>AI2D</th>
            <th>CountBenchQA</th>
            <th>refcoco</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>Qwen3vl-2b-instruct</td>
            <td>62.3</td>
            <td>26.8</td>
            <td>-</td>
            <td>72.4</td>
            <td>93.3</td>
            <td>-</td>
            <td>85.8</td>
            <td>76.9</td>
            <td>88.4</td>
            <td>-</td>
        </tr>
        <tr>
            <td>Qwen3vl-4b-instruct</td>
            <td>76.2</td>
            <td>39.7</td>
            <td>-</td>
            <td>80.3</td>
            <td>95.3</td>
            <td>-</td>
            <td>88.1</td>
            <td>84.1</td>
            <td>84.9</td>
            <td>-</td>
        </tr>
        <tr>
            <td><strong>dots.mocr</strong></td>
            <td>77.4</td>
            <td>55.3</td>
            <td>22.85</td>
            <td>73.76</td>
            <td>91.85</td>
            <td>83.2</td>
            <td>86.0</td>
            <td>82.16</td>
            <td>94.46</td>
            <td>80.03</td>
        </tr>
    </tbody>
</table>



# Quick Start
## 1. Installation
### Install dots.mocr
```shell
conda create -n dots_mocr python=3.12
conda activate dots_mocr

git clone https://github.com/rednote-hilab/dots.mocr.git
cd dots.mocr

# Install pytorch, see https://pytorch.org/get-started/previous-versions/ for your cuda version
# pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
# install flash-attn==2.8.0.post2 for faster inference
pip install -e .
```

If you have trouble with the installation, we recommend to use vLLM inference. Try official vLLM [Docker Image](https://hub.docker.com/layers/vllm/vllm-openai/v0.17.1-cu130/images/sha256-ec9b626d16b2af377662d9d31c1784aac5174b571450a1e25ffd90ddb639f2d2) for an easier setup, and follow these steps:


### Download Model Weights
> 💡**Note:** Please use a directory name without periods (e.g., `DotsMOCR` instead of `dots.mocr`) for the model save path. This is a temporary workaround pending our integration with Transformers.
```shell
python3 tools/download_model.py

# with modelscope
python3 tools/download_model.py --type modelscope
```


## 2. Deployment
### vLLM inference
We highly recommend using vLLM for deployment and inference. **Since vLLM version 0.11.0, Dots OCR has been officially integrated into vLLM with verified performance** and you can use vLLM docker image directly (e.g, `vllm/vllm-openai:v0.17.1`) to deploy the model server.

```shell
# Launch vLLM model server
## dots.mocr
CUDA_VISIBLE_DEVICES=0 vllm serve rednote-hilab/dots.mocr --tensor-parallel-size 1 --gpu-memory-utilization 0.9 --chat-template-content-format string --trust-remote-code

## dots.mocr-svg
CUDA_VISIBLE_DEVICES=0 vllm serve rednote-hilab/dots.mocr-svg --tensor-parallel-size 1 --gpu-memory-utilization 0.9 --chat-template-content-format string --trust-remote-code

# vLLM API Demo
# See dots_mocr/model/inference.py and dots_mocr/utils/prompts.py for details on parameter and prompt settings
# that help achieve the best output quality.
## document parsing
python3 ./demo/demo_vllm.py --prompt-mode prompt_layout_all_en
## web parsing
python3 ./demo/demo_vllm.py --prompt-mode prompt_web_parsing --image-path ./assets/showcase/origin/webpage_1.png
## scene spoting
python3 ./demo/demo_vllm.py --prompt-mode prompt_scene_spotting --image-path ./assets/showcase/origin/scene_1.jpg
## image parsing with svg code
python3 ./demo/demo_vllm_svg.py --prompt-mode prompt_image_to_svg
## general qa
python3 ./demo/demo_vllm_general.py
```

### Hugginface inference
```shell
python3 demo/demo_hf.py
```

<details>
<summary><b>Hugginface inference details</b></summary>

```python
import torch
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer
from qwen_vl_utils import process_vision_info
from dots_mocr.utils import dict_promptmode_to_prompt

model_path = "./weights/DotsMOCR"
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    attn_implementation="flash_attention_2",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

image_path = "demo/demo_image1.jpg"
prompt = """Please output the layout information from the PDF image, including each layout element's bbox, its category, and the corresponding text content within the bbox.

1. Bbox format: [x1, y1, x2, y2]

2. Layout Categories: The possible categories are ['Caption', 'Footnote', 'Formula', 'List-item', 'Page-footer', 'Page-header', 'Picture', 'Section-header', 'Table', 'Text', 'Title'].

3. Text Extraction & Formatting Rules:
    - Picture: For the 'Picture' category, the text field should be omitted.
    - Formula: Format its text as LaTeX.
    - Table: Format its text as HTML.
    - All Others (Text, Title, etc.): Format their text as Markdown.

4. Constraints:
    - The output text must be the original text from the image, with no translation.
    - All layout elements must be sorted according to human reading order.

5. Final Output: The entire output must be a single JSON object.
"""

messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path
                },
                {"type": "text", "text": prompt}
            ]
        }
    ]

# Preparation for inference
text = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt",
)

inputs = inputs.to("cuda")

# Inference: Generation of the output
generated_ids = model.generate(**inputs, max_new_tokens=24000)
generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
print(output_text)

```

</details>

### Hugginface inference with CPU
Please refer to [CPU inference](https://github.com/rednote-hilab/dots.ocr/issues/1#issuecomment-3148962536)


## 3. Document Parse
**Based on the OpenAI-compatible server**, you can parse an image or a PDF with:
```bash

# Parse all layout info, both detection and recognition
# Parse a single image
python3 dots_mocr/parser.py demo/demo_image1.jpg
# Parse a single PDF
python3 dots_mocr/parser.py demo/demo_pdf1.pdf --num-threads 8

# Layout detection only
python3 dots_mocr/parser.py demo/demo_image1.jpg --prompt prompt_layout_only_en

# Parse text only, except Page-header and Page-footer
python3 dots_mocr/parser.py demo/demo_image1.jpg --prompt prompt_ocr

# Render Markdown from the structured artifacts (no model calls)
python3 -m dots_mocr.render output/demo_pdf1
```

**Based on Transformers**, use the same commands and add `--use-hf`.

> Notice: Transformers is slower than the server backend.  Programmatically,
> pass `use_hf=True` to `DotsMOCRParser(...)`.

<details>
<summary><b>Output Results</b></summary>

The parser writes only structured artifacts.  Markdown is produced by
`dots_mocr.render`, which reads the manifest and can be rerun without a model.

For a single image, the parser writes `<stem>.json`, `<stem>_cleaned.json`,
`<stem>.raw.txt`, `<stem>.jpg`, and `manifest.jsonl` under
`<output>/<stem>/`.  For a PDF, the same artifacts are written per page as
`<stem>_page_N.*`, plus the run `manifest.jsonl`.

1.  **Full structured JSON** (`<stem>_page_N.json`): every detected cell, its
    original text, bounding box, category, and watermark marks.  This is the
    audit record; content is never rewritten here.
2.  **Cleaned structured JSON** (`<stem>_page_N_cleaned.json`): the projection
    used by downstream text.  Whole-cell publisher watermarks are omitted and
    content cells use `text_clean` when publisher material was removed.
    Ambiguous cells remain, with their marks, until the optional LLM pass
    resolves them.
3.  **Raw model output** (`<stem>_page_N.raw.txt`): the exact completion,
    written before parsing.  On by default; disable with `--no-raw-output`.
4.  **Layout visualization** (`<stem>_page_N.jpg`): the source page with the
    detected layout boxes drawn on it.
5.  **Run manifest** (`manifest.jsonl`): an append-only JSONL journal.  It starts
    with a run header, appends one record per finished page, and ends with a
    `run_end` record.  A run without `run_end` did not finish.  A rerun appends
    a new run record and page records to the manifest; page artifacts at the
    same paths are rewritten.
6.  **Per-page Markdown** (`<stem>_page_N.md` and `<stem>_page_N_cleaned.md`,
    or `<stem>.md` for a single image): written by the renderer.  The full
    Markdown is the audit view and deliberately keeps headers, footers, and
    watermark text.  Use `_cleaned.md` for summaries and retrieval.
7.  **Combined views** (`<stem>_combined.md` and `<stem>_combined.json`): always
    written by the renderer; they use the cleaned cells, not the audit view.
    Entries carry a `status`, and a failed page gets a numbered placeholder
    instead of silently disappearing from the combined document.

</details>

### Watermark cleaning and durable PDF runs

For layout parsing, the parser always runs a deterministic watermark pass.  It
marks:

*   `is_watermark` — the whole cell is publisher boilerplate;
*   `has_watermark` — a content cell had watermark material removed;
*   `watermark_ambiguous` — weak signals only; the cell is kept in the cleaned
    view;
*   `watermark_source`, `watermark_reason`, `watermark_confidence`, and
    `text_clean` — provenance for the decision.

Publisher material includes running headers/footers, page numbers, DOI/PII,
copyright and licence lines, and download stamps.  Scholarly metadata such as
received/accepted dates, MSC codes, and corresponding-author notes is treated as
content, not as a watermark.  The renderer's full `.md` remains the audit
view; only `_cleaned.*` and combined views are filtered.

The optional LLM pass is opt-in and only sees cells the rules could not settle:
ambiguous cells, plus content cells whose rule-cleaned text still contains a
strong publisher marker.  It never paraphrases: it can mark a whole cell as a
watermark, or name exact spans, which are validated against the sent text before
anything changes.  Requests are batched and cached across pages.

```bash
python3 dots_mocr/parser.py book.pdf --watermark-llm \
    --watermark-model-name desc-1
```

The model must be served by the same router endpoint.  If
`--watermark-model-name` is omitted, the first `--describe-model-names` entry is
used, falling back to the first `--model-names` entry.  The pass is off by
default because a wrong decision can remove scholarly content.

On 16 GB MI50/Radeon VII cards, the full 8 page workers plus two describers can
queue long figure descriptions long enough to time out.  A tested gentler
setting is 4 page requests, one description worker, and a separate text model
for the watermark pass:

```bash
python3 dots_mocr/parser.py book.pdf --output ./output \
    --model-names dots.mocr-1,dots.mocr-2 \
    --describe-model-names desc-1,desc-2 \
    --num-threads 4 --describe-num-threads 1 \
    --describe-images --watermark-llm \
    --watermark-model-name desc-2
```

To render Markdown from an existing run without calling a model:

```bash
python3 -m dots_mocr.render output/<stem> [--pages 0,3-5]
python3 -m dots_mocr.render output/<stem> --picture-images link
```

This reads `manifest.jsonl` and the page artifacts; layout rendering needs the
original PDF or image path recorded in the manifest.  Picture cells are embedded
as JPEG data URIs by default.  With `--picture-images link`, each crop is saved
as `<page-stem>_picture_N.jpg` next to the Markdown and linked relatively.  If the run
was parsed with `--describe-images`, the descriptions are used instead of
images.

### Retrying failed pages

The parser retries a filtered/degenerated page by default: `--attempts` controls
the total attempts (default 2), and each attempt uses the next seed.  Failed
attempts are archived under `retries/<page-stem>/attempt_N/`.  The base seed is
recorded in the manifest; pass `--seed` to reproduce a run.

For a completed run, retry only the failed pages with:

```bash
python3 -m dots_mocr.retry output/<stem>
```

By default it selects every page whose status is not `ok`, re-renders those
pages, and then renders the views.  Explicit selection and overrides:

```bash
python3 -m dots_mocr.retry output/<stem> --pages 106,572 --attempts 3
python3 -m dots_mocr.retry output/<stem> --ip 100.94.62.19 --port 8900
python3 -m dots_mocr.retry output/<stem> --no-render
python3 -m dots_mocr.retry output/<stem> --dry-run
```

The retry appends a new **complete run** to the manifest: unchanged page records
are copied forward and only the selected pages are replaced (`retry_of`,
`retry_attempt`, and `retried_pages` record the revision).  This keeps the
renderer's latest-run-is-the-whole-document invariant.  Old failed artifacts are
preserved under `retries/`.  The command exits nonzero if any selected page is
still degraded/error.

When a page remains failed, the renderer writes a page-numbered placeholder
into the combined Markdown and a `status`/`error` entry into the combined JSON,
so a gap in a long book is visible and searchable.


## 4. Demo
Have fun with the [live demo](https://dotsocr.xiaohongshu.com/).


### Examples for document parsing
<img src="assets/showcase/result//formula1.png" alt="formula1.png" border="0" />
<img src="assets/showcase/result/table3.png" alt="table3.png" border="0" />
<img src="assets/showcase/result/Tibetan.png" alt="Tibetan.png" border="0" />
<img src="assets/showcase/result/tradition_zh.png" alt="tradition_zh.png" border="0" />
<img src="assets/showcase/result/nl.png" alt="nl.png" border="0" />
<img src="assets/showcase/result/kannada.png" alt="kannada.png" border="0" />
<img src="assets/showcase/result/russian.png" alt="russian.png" border="0" />


### Examples for image parsing
<img src="assets/showcase/result/svg_1.png" alt="svg_1.png" border="0" />
<img src="assets/showcase/result/svg_2.png" alt="svg_2.png" border="0" />
<img src="assets/showcase/result/svg_4.png" alt="svg_4.png" border="0" />
<img src="assets/showcase/result/svg_5.png" alt="svg_5.png" border="0" />
<img src="assets/showcase/result/svg_6.png" alt="svg_6.png" border="0" />

> **Note:**
> - Inferenced by dots.mocr-svg

### Example for web parsing
<img src="assets/showcase/result/webpage_1.png" alt="webpage_1.png" border="0" />
<img src="assets/showcase/result/webpage_2.png" alt="webpage_2.png" border="0" />

### Examples for scene spotting
<img src="assets/showcase/result/scene_1.png" alt="scene_1.png" border="0" />
<img src="assets/showcase/result/scene_2.png" alt="scene_2.png" border="0" />


# Limitation & Future Work

- **Complex Document Elements:**
  - **Table&Formula**: The extraction of complex tables and mathematical formulas persists as a difficult task given the model's compact architecture.
  - **Picture**: We have adopted an SVG code representation for parsing structured graphics; however, the performance has yet to achieve the desired level of robustness.

- **Parsing Failures:** While we have reduced the rate of parsing failures compared to the previous version, these issues may still occur occasionally. We remain committed to further resolving these edge cases in future updates.


# Citation

```BibTeX
@misc{zheng2026multimodalocrparsedocuments,
      title={Multimodal OCR: Parse Anything from Documents},
      author={Handong Zheng and Yumeng Li and Kaile Zhang and Liang Xin and Guangwei Zhao and Hao Liu and Jiayu Chen and Jie Lou and Jiyu Qiu and Qi Fu and Rui Yang and Shuo Jiang and Weijian Luo and Weijie Su and Weijun Zhang and Xingyu Zhu and Yabin Li and Yiwei ma and Yu Chen and Zhaohui Yu and Guang Yang and Colin Zhang and Lei Zhang and Yuliang Liu and Xiang Bai},
      year={2026},
      eprint={2603.13032},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2603.13032},
}
```

```BibTeX
@misc{li2025dotsocrmultilingualdocumentlayout,
      title={dots.ocr: Multilingual Document Layout Parsing in a Single Vision-Language Model},
      author={Yumeng Li and Guang Yang and Hao Liu and Bowen Wang and Colin Zhang},
      year={2025},
      eprint={2512.02498},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2512.02498},
}
```
