import os
import itertools
import json

import torch
import numpy as np
from PIL import Image

import folder_paths
from .prompts import (
    SHOT_TYPES, POSES, ANGLES,
    EXPRESSION_CATEGORIES, OUTFITS, BACKGROUNDS, LIGHTING,
    QUALITY_SUFFIX, NEGATIVE_PROMPT,
)



class CharacterDatasetGenerator:
    """
    Generates a structured 100-image dataset by rotating through
    shot types, poses, angles, expressions, backgrounds, and lighting.
    Trigger word is a user-supplied text field — no file editing needed.
    """

    CATEGORY = "dataset"
    FUNCTION = "generate_dataset"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("report", "images")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),

                # ---- NEW: trigger word as a text input ----
                "trigger_word": ("STRING", {
                    "default": "ohx_character",
                    "tooltip": "The activation token your z-image LoRA was trained with.",
                }),

                "character_desc": ("STRING", {
                    "default": "woman, solo",
                    "multiline": True,
                    "tooltip": "Base description appended after the trigger. "
                               "e.g. '1girl, solo, long black hair, green eyes'",
                }),

                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF}),
                "steps": ("INT", {"default": 8, "min": 4, "max": 12}),
                "cfg": ("FLOAT", {"default": 1.2, "min": 1.0, "max": 2.0, "step": 0.1}),
                "width": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 64}),
                "sampler_name": (
                    ["euler", "euler_ancestral", "dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m", "dpmpp_2m_sde",
                     "dpmpp_3m_sde", "ddim", "uni_pc"],
                    {"default": "dpmpp_sde_gpu"},
                ),
                "scheduler": (
                    ["normal", "karras", "exponential", "sgm_uniform", "linear_quadratic", "simple"],
                    {"default": "linear_quadratic"},
                ),
                "total_images": ("INT", {"default": 100, "min": 1, "max": 500}),
                "output_subfolder": ("STRING", {"default": "char_dataset"}),
                "save_metadata_json": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "lora_stack": ("MODEL",),
            },
        }

    # ------------------------------------------------------------------
    def _pick_expression(self, angle: str, rng: np.random.Generator) -> str:
        # If back is turned to camera, always use neutral
        if "back turned" in angle:
            return rng.choice(EXPRESSION_CATEGORIES["neutral"]["items"])

        # Check if the face is clearly visible (front / slight angle / eye-level)
        is_front_facing = any(
            k in angle.lower() for k in ["front", "slight", "eye-level"]
        )

        categories = ["neutral", "smiling", "expressive"]
        if is_front_facing:
            # Target weights: 50% neutral, 30% smiling, 20% expressive
            probs = [0.50, 0.30, 0.20]
        else:
            # Side profile / top-down / low-angle: 80% neutral, 20% subtle smile
            probs = [0.80, 0.20, 0.00]

        cat_name = rng.choice(categories, p=probs)
        return rng.choice(EXPRESSION_CATEGORIES[cat_name]["items"])

    def _build_prompt_matrix(self, total: int):
        combos_base = list(itertools.product(
            SHOT_TYPES, POSES, ANGLES, OUTFITS, BACKGROUNDS, LIGHTING
        ))
        rng = np.random.default_rng(seed=12345)
        indices = np.arange(len(combos_base))
        rng.shuffle(indices)

        selected = []
        for i in range(total):
            shot, pose, angle, outfit, bg, light = combos_base[i % len(combos_base)]
            expr = self._pick_expression(angle, rng)
            # Tuple order: (shot, pose, angle, expr, outfit, bg, light)
            selected.append((shot, pose, angle, expr, outfit, bg, light))
        return selected


    def _assemble_prompt(self, trigger: str, desc: str, combo) -> str:
        shot, pose, angle, expr, outfit, bg, light = combo
        parts = [
            trigger.strip().rstrip(","),
            desc.strip().rstrip(","),
            shot,
            pose,
            angle,
            expr,
            outfit,
            bg,
            light,
            QUALITY_SUFFIX,
        ]
        # Filter out any empty strings
        parts = [p for p in parts if p]
        return ", ".join(parts)


    # ------------------------------------------------------------------
    def generate_dataset(
        self, model, clip, vae,
        trigger_word, character_desc,
        seed, steps, cfg, width, height,
        sampler_name, scheduler, total_images,
        output_subfolder, save_metadata_json,
        lora_stack=None,
    ):
        import comfy.samplers
        import comfy.sample

        active_model = lora_stack if lora_stack is not None else model

        output_dir = os.path.join(
            folder_paths.get_output_directory(), output_subfolder
        )
        os.makedirs(output_dir, exist_ok=True)

        combos = self._build_prompt_matrix(total_images)
        metadata_entries = []
        ui_images = []
        all_decoded_imgs = []
        report_lines = [
            f"Trigger word : {trigger_word}",
            f"Description  : {character_desc}",
            f"Generating {total_images} images → {output_dir}\n",
        ]

        # Encode negative once
        neg_tokens = clip.tokenize(NEGATIVE_PROMPT)
        neg_cond, neg_pooled = clip.encode_from_tokens(neg_tokens, return_pooled=True)
        negative = [[neg_cond, {"pooled_output": neg_pooled}]]

        for idx, combo in enumerate(combos):
            prompt_text = self._assemble_prompt(
                trigger_word, character_desc, combo
            )

            pos_tokens = clip.tokenize(prompt_text)
            pos_cond, pos_pooled = clip.encode_from_tokens(
                pos_tokens, return_pooled=True
            )
            positive = [[pos_cond, {"pooled_output": pos_pooled}]]

            img_seed = seed + idx

            sampler = comfy.samplers.KSampler(
                active_model,
                steps=steps,
                device=model.load_device,
                sampler=sampler_name,
                scheduler=scheduler,
                denoise=1.0,
            )

            # Get latent channels dynamically (16 for FLUX/Lumina, 4 for SD1.5/SDXL)
            latent_channels = 4
            if hasattr(active_model, "model") and hasattr(active_model.model, "latent_format"):
                latent_channels = getattr(active_model.model.latent_format, "latent_channels", 4)

            latent_tensor = torch.zeros(
                [1, latent_channels, height // 8, width // 8],
                device=model.load_device,
            )
            samples = {"samples": latent_tensor}

            noise = comfy.sample.prepare_noise(samples["samples"], img_seed)
            samples_out = comfy.sample.sample(
                active_model, noise, steps, cfg,
                sampler_name, scheduler,
                positive, negative,
                samples["samples"], denoise=1.0,
            )

            # Extract raw latent tensor safely
            if isinstance(samples_out, dict):
                sample_latent = samples_out["samples"]
            else:
                sample_latent = samples_out

            imgs = vae.decode(sample_latent)
            all_decoded_imgs.append(imgs.cpu())

            # Filename
            shot_tag = combo[0].split()[0]
            pose_tag = combo[1].replace(" ", "_")[:20]
            angle_tag = combo[2].replace(" ", "_")[:12]
            fname = f"{idx:04d}_{shot_tag}_{pose_tag}_{angle_tag}.png"
            fpath = os.path.join(output_dir, fname)

            img_np = imgs[0].cpu().numpy()
            img_np = (img_np * 255).clip(0, 255).astype(np.uint8)
            pil_img = Image.fromarray(img_np)
            pil_img.save(fpath)

            # Record UI image preview entry
            ui_images.append({
                "filename": fname,
                "subfolder": output_subfolder,
                "type": "output"
            })

            entry = {
                "file": fname,
                "prompt": prompt_text,
                "trigger_word": trigger_word,
                "negative": NEGATIVE_PROMPT,
                "seed": img_seed,
                "steps": steps,
                "cfg": cfg,
                "shot_type": combo[0],
                "pose": combo[1],
                "angle": combo[2],
                "expression": combo[3],
                "outfit": combo[4],
                "background": combo[5],
                "lighting": combo[6],
            }
            metadata_entries.append(entry)
            report_lines.append(f"[{idx+1:3d}/{total_images}] {fname}")
            print(f"  [{idx+1}/{total_images}] {fname}")

        # metadata.json
        if save_metadata_json:
            meta_path = os.path.join(output_dir, "metadata.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(metadata_entries, f, indent=2, ensure_ascii=False)
            report_lines.append(f"\nMetadata → {meta_path}")

        # Per-image .txt captions (kohya convention)
        for entry in metadata_entries:
            txt_path = os.path.join(
                output_dir,
                os.path.splitext(entry["file"])[0] + ".txt",
            )
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(entry["prompt"])

        report_lines.append("\nDone.")
        report = "\n".join(report_lines)
        print(report)

        # Concatenate generated images into a single batch tensor for output
        out_image_batch = torch.cat(all_decoded_imgs, dim=0) if all_decoded_imgs else torch.zeros((1, 64, 64, 3))

        return {
            "ui": {"images": ui_images},
            "result": (report, out_image_batch),
        }