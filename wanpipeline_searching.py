import os, sys, torch, imageio, glob, re
import numpy as np
from tqdm.auto import tqdm
from huggingface_hub import hf_hub_download
from diffusers import (
    WanImageToVideoPipeline,
    WanTransformer3DModel,
    GGUFQuantizationConfig,
    LCMScheduler, UniPCMultistepScheduler,
)
from diffusers.utils import load_image, export_to_video
from diffusers.hooks import apply_group_offloading
import diffusers
from diffusers.loaders.lora_conversion_utils import _convert_non_diffusers_wan_lora_to_diffusers
from PIL import Image
import safetensors 
import torch.nn.functional as F
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
diffusers.logging.set_verbosity_info()

_orig_sdpa = F.scaled_dot_product_attention

workspace_dir = "/workspace/hf_cache"
os.environ["HF_HOME"] = "/workspace/hf_cache"
out_dir = "raw_frames"
os.makedirs(out_dir, exist_ok=True)
os.makedirs("videos/", exist_ok=True)

max_memory={0: "48GB"}
offload_device = "cpu"
onload_device = "cuda"

NEGATIVE = "bright colors, overexposed, motion blur, static, blurred details, subtitles, watermark, style, artwork, painting, picture, still, worst quality, low quality, jpeg artifacts, ugly, extra fingers, poorly drawn hands, poorly drawn face, deformed, disfigured, malformed limbs, fused fingers, cluttered background, many people in background, walking backwards, distorted face, distorted features, blurry eyes"

lora_path = hf_hub_download(
    repo_id="Kijai/WanVideo_comfy",
    filename="Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank128_bf16.safetensors",
)

def _patched_sdpa(*a, **k):
    k.pop("enable_gqa", None)
    return _orig_sdpa(*a, **k)


F.scaled_dot_product_attention = _patched_sdpa


def get_first_and_last_frame(folder_path):
    frames = sorted(glob.glob(os.path.join(folder_path, "*.png")))
    if not frames:
        raise FileNotFoundError
    return load_image(Image.open(frames[0])).convert("RGB"), load_image(Image.open(frames[-1])).convert("RGB")


def get_last_frame_number(folder_path):
    frames = sorted(glob.glob(os.path.join(folder_path, "*.png")))
    if not frames:
        raise FileNotFoundError
    return int(re.search(r'\d+', os.path.basename(frames[-1])).group())

def to_pil(im):
    if isinstance(im, Image.Image):
        return im.convert("RGB")
    if isinstance(im, np.ndarray):
        arr = im
        if arr.dtype != np.uint8:
            mn = float(arr.min())
            mx = float(arr.max())
            if mx <= 1.0 and mn >= 0.0:
                arr = (arr * 255.0).round().astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3:
            return Image.fromarray(arr, "RGB")
        if arr.ndim == 3 and arr.shape[2] == 4:
            return Image.fromarray(arr, "RGBA").convert("RGB")
        if arr.ndim == 2:
            return Image.fromarray(arr, "L").convert("RGB")
    raise TypeError(f"Unsupported frame type {type(im)}")

print("Loading wan2.2_i2v_high_noise and low noise")
t_hi = WanTransformer3DModel.from_single_file(
    "https://huggingface.co/bullerwins/Wan2.2-I2V-A14B-GGUF/blob/main/wan2.2_i2v_high_noise_14B_Q8_0.gguf",
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
    torch_dtype=torch.bfloat16,
    config="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
    subfolder="transformer",
)

t_lo = WanTransformer3DModel.from_single_file(
    "https://huggingface.co/bullerwins/Wan2.2-I2V-A14B-GGUF/blob/main/wan2.2_i2v_low_noise_14B_Q8_0.gguf",
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
    torch_dtype=torch.bfloat16,
    config="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
    subfolder="transformer",
)
print("Loaded wan2.2_i2v_high_noise and low noise")


pipe = WanImageToVideoPipeline.from_pretrained(
    "Wan-AI/Wan2.2-I2V-A14B-Diffusers", 
    torch_dtype=torch.bfloat16, 
    transformer=t_hi,
    transformer_2=t_lo,
    max_memory=max_memory,
)

# pipe.vae.enable_group_offload(onload_device=onload_device, offload_device=offload_device, offload_type="leaf_level")
# pipe.transformer.enable_group_offload(onload_device=onload_device, offload_device=offload_device, offload_type="leaf_level")
pipe.transformer_2.enable_group_offload(onload_device=onload_device, offload_device=offload_device, offload_type="leaf_level")
# apply_group_offloading(pipe.text_encoder, onload_device=onload_device, offload_device=offload_device, offload_type="block_level", num_blocks_per_group=4)

pipe.to("cuda")

pipe.load_lora_weights(
   "Kijai/WanVideo_comfy", 
    weight_name="Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank128_bf16.safetensors", 
    adapter_name="lightning"
)

kwargs = {}
kwargs["load_into_transformer_2"] = True

pipe.load_lora_weights(
  "Kijai/WanVideo_comfy", 
            weight_name="Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank128_bf16.safetensors", 
    adapter_name="lightning_2", **kwargs
)
pipe.set_adapters(["lightning", "lightning_2"], adapter_weights=[3., 1.5])


fimg = load_image(Image.open("input_pics/rebecca_ai_unpix.png")).convert("RGB")
out_dir = "raw_frames"

generator = torch.Generator(device="cuda").manual_seed(42)

def generate_sequence(
    pipe,
    image,
    prompt,
    negative_prompt=NEGATIVE,
    num_inference_steps=8,
    guidance_scale=1.0,
    num_frames=96,
    height=1024,
    width=1024,
    last_image=None,
    out_dir=out_dir,
    video_path="videos/output.mp4",
    frame_offset=0,
    fps=16
):
    print(f"Starting generation: {prompt[:50]}...")  # short preview of prompt

    if last_image:
        frames = pipe(
            image=image,
            last_image=last_image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            num_frames=num_frames,
            height=height,
            width=width,
        ).frames[0]
    else:
        frames = pipe(
            image=image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            num_frames=num_frames,
            height=height,
            width=width,
        ).frames[0]

    for i, im in enumerate(frames):
        to_pil(im).save(os.path.join(out_dir, f"frame_{frame_offset + i + 1:03d}.png"))

    export_to_video(frames, video_path, fps=fps)
    print(f"Video saved: {video_path}")

generate_sequence(
    pipe=pipe,
    image=fimg,
    last_image=fimg,
    prompt="""
Character: Rebecca from Cyberpunk: Edgerunners. She is petite, muscular, with wild blue hair and large, expressive eyes. She wears her iconic yellow top and shorts, with bandages on her limbs. Style is a direct blend of the anime's art style with cinematic lighting.

Core Shot: Static side-view, full body, as if in a 2D platformer. Character is centered, facing right (or left). Background has depth (parallax layers) to emphasize the 2.5D effect.

Beat Breakdown:

Beat 1 (0–24f)

Shot & Lens: Full-body side view, "flat" 2D perspective. Static camera, as if on a side-scrolling plane.

Action: Rebecca stands in an idle pose, facing right. She shifts her weight from one foot to the other, bouncing slightly on her heels. She cracks her neck side to side with a cocky, impatient expression. Her large "Gonk" tattoo is visible on her thigh. Background cityscape is slightly blurred but recognizable as Night City.

Beat 2 (24–48f)

Shot Size: Same. Camera remains locked.

Action: She turns her head to look directly at the camera (breaking the fourth wall with a fierce grin). She then brings up her right arm, flexing it and checking her oversized "Guts" shotgun (or her cybernetic fist) with a satisfied smirk. The neon lights of the background glint off the metal of her weapon/arm.

Beat 3 (48–72f)

Action: Dynamic anticipation pose. Rebecca crouches down low, coiling like a spring. Her hair and jacket (if present) show slight motion blur from the quick movement. Her expression changes to one of focused aggression. The background might subtly blur or a speed line effect appears behind her, suggesting imminent movement.

Beat 4 (72–96f)

Action: She launches into a powerful jump or dash to the right. Full extension of the body, one leg bent for push-off, the other stretched back. She holds her weapon ready. A strong, dynamic motion blur trails her movement. The background layers (distant buildings, neon signs) move slightly left (parallax scroll), creating the illusion of forward momentum while the camera remains fixed on her horizontal plane.

Technical Details:

Lighting: Dramatic, high-contrast neon lighting from the side (simulating signs, holograms). Strong rim light outlines her silhouette against the background. Deep shadows on the side away from the light source.

Color Grade: Vibrant, saturated anime colors. Predominantly purples, pinks, and deep blues of Night City, with her yellow clothing and pink hair as vivid focal points. High contrast.

Stability & Style: Character design, proportions, and colors must remain 100% consistent with the Edgerunners anime style. The side-view perspective must not break; all movement happens on a 2D plane relative to the camera. Background uses parallax layers for depth without breaking the side-scroller illusion.
""",
    negative_prompt=NEGATIVE
)


limg = load_image(Image.open("raw_frames/frame_193.png")).convert("RGB")

# generate_sequence(
#     pipe=pipe,
#     image=limg,
#     last_image=fimg,
#     prompt="""
# Cyberpunk girl close-up, framed from torso up, slender but strong build, black leather jacket reflecting neon lights. Combination of cinematic realism and anime style.
# Beat Breakdown:
# Beat 1 (0–24f)

# Shot Size: Medium Close-upLens: 50mm
# Camera Movement: Steady, slight dolly-in (~10%)
# Action: Girl facing forward, visor glowing faintly blue; subtle breathing motion noticeable through the chest rising and falling gently. Background consists of cityscape reflected in her visor.
# Beat 2 (24–48f)

# Shot Size: Same as before
# Action: The girl tilts her head slightly downward then upward, revealing more of her facial features beneath the visor. Light reflects off her glasses and creates a playful effect on her visor. Neon signs in the background remain blurred yet vibrant.
# Beat 3 (48–72f)

# Camera Move: Arcs left by approximately 45 degrees around her torso
# Action: Slow rotation of her head to follow the camera's movement, followed by an elegant shoulder turn showcasing her combat-readiness. Armor plates glisten softly against the ambient lighting.
# Beat 4 (72–96f)

# Shot Size: Close-up (85mm lens), shallow depth-of-field
# Camera Position: Settles behind the girl’s right sideReveal: Full view of her armored spine and back of head, with small glowing components embedded within the metallic structure at key points such as neck and shoulder joints. Horizon remains stable throughout this sequence.
# Technical Details:

# Lighting: Moody neon hues dominate the scene, casting stronger highlights on the visor while maintaining a softer rim-light along her shoulders for added dimensionality. Wet surfaces reflect additional colors, enhancing the overall visual complexity.

# Color Grade: Teal-Orange contrast, cinematic HDR tone mapping enhances both the shadowy details and bright highlights without over-saturating any single area.

# Stability: Armor maintains consistency across all frames, visor glow remains steady, no breakage or glitches in facial structure or spinal design occur during transitions between beats.
# """,
#     frame_offset=96*1,
#     out_dir=out_dir,
#     video_path="videos/output1.mp4"
# )

# """
# Robo-soldier in dark neon-lit alley at night, armored plating wet from rain, glowing orange visor; cinematic photoreal style.

# Beat 1 (0–24f): medium-wide, 35 mm, eye-level; steady dolly-in ~20%; robo-soldier walks forward, heavy steps, arms swaying; neon signs flicker; horizon steady.  
# Beat 2 (24–48f): camera cranes upward fast ~2 m, tilt down; leap moment, soldier crouches and jumps; frame holds his midair posture, legs bent, arms extended slightly.  
# Beat 3 (48–72f): camera arcs overhead ~120°, top-down angle; captures body at jump apex, glowing visor visible, then falling back down; shallow depth of field.  
# Beat 4 (72–96f): camera drops behind soldier, medium shot, 50 mm; tracks backward as soldier lands hard, knees bend, dust splash; then resumes forward walk, seen from back.  

# Lighting: wet alley reflections, cold blue fill + orange visor glow.  
# Color grade: teal–orange cinematic HDR.  
# Stability: armor intact, visor glow constant, background fixed.  

# Neg: static, motion blur, distorted limbs, extra fingers, poorly drawn face, artifacts.
# """,