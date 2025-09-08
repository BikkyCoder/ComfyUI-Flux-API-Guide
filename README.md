# ComfyUI Flux API Guide

## 📌 Introduction

Welcome to the ComfyUI Flux API! This guide will help you generate amazing images using ComfyUI's powerful image generation capabilities. Before diving into the code, let's understand what you need and how to use it effectively.

## 🚀 Prerequisites

Before you start, make sure you have:

1. Python installed on your system
2. ComfyUI installed and running
3. The following model files in your ComfyUI models directory:
   - `flux1-krea-dev_fp8_scaled.safetensors` (Main model)
   - `ae.safetensors` (VAE model)
   - `t5xxl_fp8_e4m3fn.safetensors` (CLIP model)
   - `clip_l.safetensors` (CLIP model)

## 🛠️ Setup

1. Install required Python packages:
```bash
pip install requests uuid
```

2. Make sure ComfyUI is running on your machine (default URL: http://127.0.0.1:8199)

## 💡 How to Use

### Basic Usage

1. Create a new Python file named `comfyui_api.py`
2. Copy the complete code (provided at the end of this guide)
3. Run the script:
```bash
python comfyui_api.py
```

### Customizing Your Generation

You can easily customize your image generation by modifying these parameters:

1. **Image Prompt**:
```python
POSITIVE_PROMPT = "your detailed description here"
NEGATIVE_PROMPT = "what you don't want in the image"
```

2. **Image Size**:
```python
WIDTH = 1024   # width in pixels
HEIGHT = 1024  # height in pixels
```

3. **Generation Quality**:
```python
STEPS = 25     # more steps = more detail but slower
CFG = 7        # how closely to follow the prompt
```

## 🎨 Example Configurations

### Landscape Photography
```python
POSITIVE_PROMPT = "beautiful landscape with mountains, sunset, highly detailed, photorealistic"
NEGATIVE_PROMPT = "blurry, low quality, distorted"
WIDTH = 1024
HEIGHT = 768
STEPS = 30
```

### Portrait Photography
```python
POSITIVE_PROMPT = "portrait of a person, professional photography, studio lighting"
NEGATIVE_PROMPT = "blurry, low quality, distorted, extra limbs"
WIDTH = 768
HEIGHT = 1024
STEPS = 25
```

### Car Rendering
```python
POSITIVE_PROMPT = "professional photograph of a red sports car on a mountain road at sunset, dramatic lighting, highly detailed, 8k resolution"
NEGATIVE_PROMPT = "blurry, low quality, distorted, bad proportions"
WIDTH = 1024
HEIGHT = 576
STEPS = 35
```

## 📝 Tips for Best Results

1. **Prompts**:
   - Be specific and detailed
   - Include artistic style references
   - Mention technical aspects (e.g., "highly detailed", "8k resolution")

2. **Image Sizes**:
   - 512x512: Quick tests
   - 1024x1024: Best balance
   - Custom ratios for specific needs (e.g., 1024x768 for landscapes)

3. **Generation Parameters**:
   - STEPS: 20-50 (higher = more detail but slower)
   - CFG: 7-14 (higher = stronger prompt adherence)

## 🔧 Troubleshooting

### Common Issues and Solutions

1. **Connection Errors**:
   - Verify ComfyUI is running
   - Check the URL (default: http://127.0.0.1:8199)
   - Restart ComfyUI if needed

2. **Model Errors**:
   - Verify all model files are present
   - Check filenames match exactly
   - Update models if needed

3. **Generation Issues**:
   - Check GPU memory
   - Reduce image size if needed
   - Try simpler prompts first

## 🆘 Need Help?

If you run into problems:
1. Check error messages in the console
2. Verify all prerequisites are met
3. Start with default settings
4. Try simpler prompts first

## 📄 Complete Code

Here's the complete code for the API. Create a new file named `comfyui_api.py` and paste this code:

```python
import json
import uuid
import requests
import time


POSITIVE_PROMPT = "a bmw m3 gtr racing on a track, highly detailed, photorealistic"
NEGATIVE_PROMPT = "blurry, low quality, distorted"
COMFYUI_URL = "http://127.0.0.1:8199"
SEED = 198056775669251
STEPS = 25
WIDTH = 1024
HEIGHT = 1024
CFG = 1
CHECHPOINT_NAME = "flux1-krea-dev_fp8_scaled.safetensors"


def create_workflow():
    workflow = {
        "8": {
            "inputs": {"samples": ["31", 0], "vae": ["39", 0]},
            "class_type": "VAEDecode",
            "_meta": {"title": "VAE Decode"},
        },
        "9": {
            "inputs": {
                "filename_prefix": "flux_krea/flux_krea",
                "images": ["8", 0],
            },
            "class_type": "SaveImage",
            "_meta": {"title": "Save Image"},
        },
        "27": {
            "inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": 1},
            "class_type": "EmptySD3LatentImage",
            "_meta": {"title": "EmptySD3LatentImage"},
        },
        "31": {
            "inputs": {
                "seed": SEED,
                "steps": STEPS,
                "cfg": CFG,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1,
                "model": ["38", 0],
                "positive": ["45", 0],
                "negative": ["42", 0],
                "latent_image": ["27", 0],
            },
            "class_type": "KSampler",
            "_meta": {"title": "KSampler"},
        },
        "38": {
            "inputs": {"unet_name": CHECHPOINT_NAME, "weight_dtype": "default"},
            "class_type": "UNETLoader",
            "_meta": {"title": "Load Diffusion Model"},
        },
        "39": {
            "inputs": {"vae_name": "ae.safetensors"},
            "class_type": "VAELoader",
            "_meta": {"title": "Load VAE"},
        },
        "40": {
            "inputs": {
                "clip_name1": "t5xxl_fp8_e4m3fn.safetensors",
                "clip_name2": "clip_l.safetensors",
                "type": "flux",
                "device": "default",
            },
            "class_type": "DualCLIPLoader",
            "_meta": {"title": "DualCLIPLoader"},
        },
        "42": {
            "inputs": {"conditioning": ["45", 0]},
            "class_type": "ConditioningZeroOut",
            "_meta": {"title": "ConditioningZeroOut"},
        },
        "45": {
            "inputs": {"text": POSITIVE_PROMPT, "clip": ["40", 0]},
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "CLIP Text Encode (Prompt)"},
        },
    }
    return workflow


def generate_client_id():
    return str(uuid.uuid4())


def submit_workflow():
    workflow = create_workflow()
    client_id = generate_client_id()

    payload = {"prompt": workflow, "client_id": client_id}

    print(f"Sending request to {COMFYUI_URL}/prompt")

    response = requests.post(f"{COMFYUI_URL}/prompt", json=payload)

    if response.status_code != 200:
        print(f"Error: {response.status_code}")
        return None

    response_data = response.json()
    prompt_id = response_data.get("prompt_id")
    print("Queued prompt:", prompt_id)
    return prompt_id


def wait_for_completion(prompt_id):
    print("Waiting for generation to complete...")

    while True:
        time.sleep(2)
        status_response = requests.get(f"{COMFYUI_URL}/history/{prompt_id}")

        if status_response.status_code != 200:
            print(f"\nError checking status: {status_response.status_code}")
            continue

        try:
            status_data = status_response.json()
        except json.JSONDecodeError:
            print("No JSON returned", end="\r", flush=True)
            continue

        if prompt_id in status_data:
            execution_data = status_data[prompt_id]

            if "status" in execution_data:
                status = execution_data["status"]

                if status.get("error"):
                    print("Error while executing:", status["error"])
                    return None

                if status.get("completed", False):
                    print("Generation completed!")
                    return status_data

        print("Generating Image...", end="\r", flush=True)


def download_image(status_data, prompt_id):
    if prompt_id not in status_data or "outputs" not in status_data[prompt_id]:
        print("No output found in status data.")
        return

    outputs = status_data[prompt_id]["outputs"]
    images_downloaded = 0

    for node_id, output in outputs.items():
        if "images" in output:
            for image_info in output["images"]:
                filename = image_info.get("filename")
                subfolder = image_info.get("subfolder", "")

                view_params = {"filename": filename, "type": "output"}
                if subfolder:
                    view_params["subfolder"] = subfolder

                print(f"Downloading: {filename}")
                image_response = requests.get(f"{COMFYUI_URL}/view", params=view_params)

                if image_response.status_code == 200:
                    output_filename = f"output_{filename}"
                    with open(output_filename, "wb") as image_file:
                        image_file.write(image_response.content)
                    print(f"Image saved as {output_filename}")
                    images_downloaded += 1
                else:
                    print(f"Error downloading image: {image_response.status_code}")

    if images_downloaded == 0:
        print("No images were downloaded.")
    else:
        print(f"Successfully downloaded {images_downloaded} image(s)")


def main():
    print("=" * 50)
    print("comfyUI flux Dev Image Generation")
    print("=" * 50)

    prompt_id = submit_workflow()
    if not prompt_id:
        print("Failed to generate image.")
        return

    status_data = wait_for_completion(prompt_id=prompt_id)

    if not status_data:
        print("Image generation failed or cancelled.")
        return

    download_image(status_data, prompt_id)


if __name__ == "__main__":
    main()
```

### Step 3: Prepare Your Environment
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [API Reference](#api-reference)
- [Examples](#examples)
- [Troubleshooting](#troubleshooting)

## Prerequisites
Before using this API, ensure you have:
1. ComfyUI installed and running locally
2. Python 3.x installed
3. Required model files:
   - `flux1-krea-dev_fp8_scaled.safetensors` (Main checkpoint)
   - `ae.safetensors` (VAE model)
   - `t5xxl_fp8_e4m3fn.safetensors` (CLIP model)
   - `clip_l.safetensors` (CLIP model)

## Installation

1. Clone the repository or download the script
2. Install required dependencies:
```bash
pip install requests uuid
```

## Configuration
The API comes with default configuration parameters that can be modified:

```python
COMFYUI_URL = "http://127.0.0.1:8199"  # ComfyUI server URL
POSITIVE_PROMPT = "a bmw m3 gtr racing on a track, highly detailed, photorealistic"
NEGATIVE_PROMPT = "blurry, low quality, distorted"
SEED = 198056775669251
STEPS = 25
WIDTH = 1024
HEIGHT = 1024
CFG = 1
CHECHPOINT_NAME = "flux1-krea-dev_fp8_scaled.safetensors"
```

## Usage

### Basic Usage
```python
from comfyui_api import main

# Run the image generation pipeline
if __name__ == "__main__":
    main()
```

### Custom Configuration
You can modify the global variables at the top of the script to customize:
- Image dimensions (WIDTH, HEIGHT)
- Generation parameters (STEPS, CFG, SEED)
- Prompts (POSITIVE_PROMPT, NEGATIVE_PROMPT)
- Model checkpoint (CHECHPOINT_NAME)

## API Reference

### Core Functions

#### `create_workflow()`
Creates a ComfyUI workflow configuration with all necessary nodes for image generation.

**Returns:**
- `dict`: A workflow configuration dictionary

#### `generate_client_id()`
Generates a unique client ID for the ComfyUI request.

**Returns:**
- `str`: UUID string

#### `submit_workflow()`
Submits the workflow to ComfyUI server and initiates the generation process.

**Returns:**
- `str`: Prompt ID if successful
- `None`: If submission fails

#### `wait_for_completion(prompt_id)`
Monitors the generation process and waits for completion.

**Parameters:**
- `prompt_id` (str): The ID of the submitted prompt

**Returns:**
- `dict`: Status data if generation completes successfully
- `None`: If generation fails

#### `download_image(status_data, prompt_id)`
Downloads the generated images from the ComfyUI server.

**Parameters:**
- `status_data` (dict): Generation status data
- `prompt_id` (str): The ID of the completed prompt

### Workflow Structure
The API creates a workflow with the following nodes:
1. UNETLoader (Load Diffusion Model)
2. VAELoader (Load VAE)
3. DualCLIPLoader (Load CLIP models)
4. EmptySD3LatentImage (Create latent space)
5. CLIPTextEncode (Process prompt)
6. KSampler (Generate image)
7. VAEDecode (Convert to image)
8. SaveImage (Save result)

## 🎨 Examples

### Generate a Landscape
```python
POSITIVE_PROMPT = "beautiful landscape with mountains, sunset, highly detailed, photorealistic"
NEGATIVE_PROMPT = "blurry, low quality, distorted"
WIDTH = 1024
HEIGHT = 768
STEPS = 30
```

### Generate a Portrait
```python
POSITIVE_PROMPT = "portrait of a person, professional photography, studio lighting"
NEGATIVE_PROMPT = "blurry, low quality, distorted, extra limbs"
WIDTH = 768
HEIGHT = 1024
STEPS = 25
```

## 🔧 Troubleshooting

### Common Issues and Solutions

1. **"Connection Error" or Can't Connect to ComfyUI**
   - Make sure ComfyUI is running
   - Check if the URL is correct (default: http://127.0.0.1:8199)
   - Try restarting ComfyUI

2. **"Model not found" Error**
   - Verify all model files are in your ComfyUI models folder
   - Check if the filenames match exactly
   - Download missing models from the official sources

3. **"No images were downloaded"**
   - Check if ComfyUI has write permissions
   - Verify enough disk space
   - Try running the script again

## 📝 Tips for Best Results

1. **Prompts**: Be specific and detailed in your prompts
   ```python
   POSITIVE_PROMPT = "professional photograph of a red sports car on a mountain road at sunset, dramatic lighting, highly detailed, 8k resolution"
   ```

2. **Image Size**: Larger isn't always better
   - 512x512: Quick generations, good for testing
   - 1024x1024: Best balance of quality and speed
   - Above 1024: May require more GPU memory

3. **Steps and CFG**:
   - Higher steps (30-50) = more detailed but slower
   - Higher CFG (7-14) = stronger adherence to prompt

## 🆘 Need Help?

If you encounter any issues or have questions:
1. Check the troubleshooting section above
2. Verify your ComfyUI installation
3. Make sure all required models are present
4. Try with the default settings first

Happy generating! 🎨✨
