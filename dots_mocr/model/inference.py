import requests
from dots_mocr.utils.image_utils import PILimage_to_base64
from openai import OpenAI
import os


def inference_with_vllm(
        image,
        prompt, 
        protocol="http",
        ip="localhost",
        port=8000,
        temperature=0.1,
        top_p=0.9,
        max_completion_tokens=32768,
        model_name='rednote-hilab/dots.mocr',
        system_prompt=None,
        seed=None,
        ):
    
    addr = f"{protocol}://{ip}:{port}/v1"
    client = OpenAI(api_key="{}".format(os.environ.get("API_KEY", "0")), base_url=addr)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url":  PILimage_to_base64(image)},
                },
                {"type": "text", "text": f"<|img|><|imgpad|><|endofimg|>{prompt}"}  # if no "<|img|><|imgpad|><|endofimg|>" here,vllm v1 will add "\n" here
            ],
        }
    )
    try:
        request = dict(
            messages=messages,
            model=model_name,
            max_completion_tokens=max_completion_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        if seed is not None:
            request["seed"] = seed
        response = client.chat.completions.create(**request)
        response = response.choices[0].message.content
        return response
    except requests.exceptions.RequestException as e:
        print(f"request error: {e}")
        return None


def inference_text_with_vllm(
        prompt,
        protocol="http",
        ip="localhost",
        port=8000,
        temperature=0.0,
        top_p=1.0,
        max_completion_tokens=512,
        model_name='rednote-hilab/dots.mocr',
        system_prompt=None,
        timeout=120.0,
        ):
    """Text-only chat completion, used for watermark adjudication.

    This deliberately does not send an image.  The watermark pass works on the
    OCR text and geometry that are already in the page JSON, so it can run on a
    small text model and never re-runs the vision encoder.

    The short timeout and disabled retries keep a sick text model from holding
    page workers indefinitely; the caller keeps the deterministic marks.
    """
    addr = f"{protocol}://{ip}:{port}/v1"
    client = OpenAI(
        api_key="{}".format(os.environ.get("API_KEY", "0")),
        base_url=addr,
        timeout=timeout,
        max_retries=0,
    )
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    try:
        response = client.chat.completions.create(
            messages=messages,
            model=model_name,
            max_completion_tokens=max_completion_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        return response.choices[0].message.content
    except Exception as e:
        # A failed adjudication is not a failed page: the caller keeps the
        # deterministic marks and the page is still usable.
        print(f"watermark text request error: {e}")
        return None

