from xml.etree import ElementTree
import os
import json
import re

import torch
import numpy as np
from PIL import Image

import folder_paths
from .prompts import (
    SHOT_TYPES as DEFAULT_SHOT_TYPES,
    POSES as DEFAULT_POSES,
    ANGLES as DEFAULT_ANGLES,
    EXPRESSION_CATEGORIES as DEFAULT_EXPRESSIONS,
    OUTFITS as DEFAULT_OUTFITS,
    BACKGROUNDS as DEFAULT_BACKGROUNDS,
    LIGHTING as DEFAULT_LIGHTING,
    QUALITY_SUFFIX, NEGATIVE_PROMPT, VARIABLE_POOLS,
)

WILDCARD_PATTERN = re.compile(r"\{([^{}]+)\}")


class DatasetPromptConfig:
    """
    Custom node to configure prompt lists directly in the ComfyUI node UI.
    """
    CATEGORY = "dataset"
    FUNCTION = "get_config"
    RETURN_TYPES = ("DATASET_PROMPTS",)
    RETURN_NAMES = ("prompt_config",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "Shot Types": ("STRING", {
                    "default": "\n".join(DEFAULT_SHOT_TYPES),
                    "multiline": True,
                    "tooltip": "One shot type per line",
                }),
                "Poses": ("STRING", {
                    "default": "\n".join(DEFAULT_POSES),
                    "multiline": True,
                    "tooltip": "One pose per line",
                }),
                "Camera Angles": ("STRING", {
                    "default": "\n".join(DEFAULT_ANGLES),
                    "multiline": True,
                    "tooltip": "One camera angle per line",
                }),
                "Outfits": ("STRING", {
                    "default": "\n".join(DEFAULT_OUTFITS),
                    "multiline": True,
                    "tooltip": "One outfit per line",
                }),
                "Backgrounds": ("STRING", {
                    "default": "\n".join(DEFAULT_BACKGROUNDS),
                    "multiline": True,
                    "tooltip": "One background per line",
                }),
                "Lighting": ("STRING", {
                    "default": "\n".join(DEFAULT_LIGHTING),
                    "multiline": True,
                    "tooltip": "One lighting setup per line",
                }),
            }
        }

    def get_config(self, **kwargs):
        def parse_lines(text):
            return [line.strip() for line in text.splitlines() if line.strip()]
            
        config = {
            "SHOT_TYPES": parse_lines(kwargs.get("Shot Types", "")) or DEFAULT_SHOT_TYPES,
            "POSES": parse_lines(kwargs.get("Poses", "")) or DEFAULT_POSES,
            "ANGLES": parse_lines(kwargs.get("Camera Angles", "")) or DEFAULT_ANGLES,
            "OUTFITS": parse_lines(kwargs.get("Outfits", "")) or DEFAULT_OUTFITS,
            "BACKGROUNDS": parse_lines(kwargs.get("Backgrounds", "")) or DEFAULT_BACKGROUNDS,
            "LIGHTING": parse_lines(kwargs.get("Lighting", "")) or DEFAULT_LIGHTING,
        }
        return (config,)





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

                "negative_prompt": ("STRING", {
                    "default": NEGATIVE_PROMPT,
                    "multiline": True,
                    "tooltip": "Negative prompt applied to all generated images.",
                }),

                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF}),
                "steps": ("INT", {"default": 8, "min": 4, "max": 50}),
                "cfg": ("FLOAT", {"default": 1.2, "min": 0.1, "max": 5.0, "step": 0.1}),
                "width": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 64}),
                "sampler_name": (
                    ["euler", "euler_ancestral", "dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m", "dpmpp_2m_sde",
                     "dpmpp_3m_sde", "ddim", "uni_pc", "res_2s"],
                    {"default": "dpmpp_sde_gpu"},
                ),
                "scheduler": (
                    ["normal", "karras", "exponential", "sgm_uniform", "linear_quadratic", "ddim_uniform", "simple", "beta", "kl_optimal" ],
                    {"default": "linear_quadratic"},
                ),
                "total_images": ("INT", {"default": 100, "min": 1, "max": 500}),
                "output_subfolder": ("STRING", {"default": "my_dataset"}),
                "save_metadata_json": ("BOOLEAN", {"default": True}),
                "save_outputs": ("BOOLEAN", {"default": True, "tooltip": "Save images and captions to disk. Off = preview only."}),
                "preview_mode": ("BOOLEAN", {"default": True, "tooltip": "Show preview thumbnails on node"}),
            },
            "optional": {
                "prompt_config": ("DATASET_PROMPTS",),
            },
        }

    # ------------------------------------------------------------------
    def _resolve_wildcards(self, text: str, rng: np.random.Generator) -> str:
        """
        Resolves two kinds of {...} tokens in a prompt fragment:
          - {optA|optB|optC}  -> picks one alternative at random, every time
          - {name} / {name3}  -> looks up VARIABLE_POOLS[base_name] (name with
                                  trailing digits stripped) and picks a random
                                  value from it. The SAME token text (e.g. both
                                  occurrences of "color1") reuses the same picked
                                  value within this call; a DIFFERENT token
                                  (e.g. "color2") is randomized independently.
        Unknown variable names are left untouched (with a one-line console
        warning) so a typo doesn't silently vanish or crash generation.
        """
        resolved_vars = {}

        def _replace(m: "re.Match") -> str:
            token = m.group(1).strip()

            if "|" in token:
                options = [o.strip() for o in token.split("|") if o.strip()]
                return str(rng.choice(options)) if options else ""

            if token in resolved_vars:
                return resolved_vars[token]

            base_name = token.rstrip("0123456789")
            pool = VARIABLE_POOLS.get(base_name)
            if pool:
                value = str(rng.choice(pool))
            else:
                print(f"  [dataset_generator] Warning: unknown wildcard variable '{{{token}}}' "
                      f"(no pool named '{base_name}' in VARIABLE_POOLS) — left as-is.")
                value = m.group(0)

            resolved_vars[token] = value
            return value

        return WILDCARD_PATTERN.sub(_replace, text)

    def _pick_shot_type(self, shot_list: list, rng: np.random.Generator) -> str:
        # Distribution: 75% close-up / portrait / medium, 15% wide shot, 10% full-body.
        # These are CATEGORY totals, so each item's weight is the category total
        # divided by how many items fall in that category (not a flat per-item weight).
        CATEGORY_TOTALS = {"close": 0.75, "full_body": 0.10, "other": 0.15}

        def categorize(s_lower: str) -> str:
            if any(k in s_lower for k in ["extreme close-up", "close-up", "medium shot", "portrait"]):
                return "close"
            elif "full-body" in s_lower or "head to toe" in s_lower:
                return "full_body"
            return "other"

        cats = [categorize(s.lower()) for s in shot_list]
        counts = {c: cats.count(c) for c in set(cats)}
        weights = [CATEGORY_TOTALS[c] / counts[c] for c in cats]

        sum_w = sum(weights)
        probs = [w / sum_w for w in weights]
        return rng.choice(shot_list, p=probs)

    def _pick_expression(self, shot_type: str, angle: str, rng: np.random.Generator) -> str:
        # Dynamic Rule 1: Back turned or wide/full-body shots skip subtle lip/facial expressions
        is_distant = any(k in shot_type.lower() for k in ["wide", "full-body", "head to toe", "knees up"])
        if "back turned" in angle.lower() or is_distant:
            return "neutral expression"

        # Dynamic Rule 2: Close-ups & portraits get rich expressions (50% neutral, 30% smiling, 20% expressive)
        is_front_facing = any(
            k in angle.lower() for k in ["front", "slight", "eye-level"]
        )

        categories = ["neutral", "smiling", "expressive"]
        if is_front_facing:
            probs = [DEFAULT_EXPRESSIONS[c]["weight"] for c in categories]
        else:
            # Non-front-facing shots skip "expressive" entirely and lean neutral
            probs = [0.80, 0.20, 0.00]

        cat_name = rng.choice(categories, p=probs)
        return rng.choice(DEFAULT_EXPRESSIONS[cat_name]["items"])

    def _pick_pose(self, shot_type: str, pose_list: list, rng: np.random.Generator) -> str:
        # Dynamic Rule 3: Close-up / portrait shots filtered to face-compatible poses
        # (kept consistent with the "close" category used in _pick_shot_type)
        if any(k in shot_type.lower() for k in ["extreme close-up", "close-up", "portrait"]):
            compatible = [p for p in pose_list if any(k in p.lower() for k in ["standing", "relaxed", "looking", "facing", "casual"])]
            if compatible:
                return rng.choice(compatible)
        return rng.choice(pose_list)

    def _build_prompt_matrix(self, total: int, user_seed: int = 42, custom_prompts: dict = None):
        rng = np.random.default_rng(seed=user_seed)

        shot_list = custom_prompts.get("SHOT_TYPES", DEFAULT_SHOT_TYPES) if custom_prompts else DEFAULT_SHOT_TYPES
        pose_list = custom_prompts.get("POSES", DEFAULT_POSES) if custom_prompts else DEFAULT_POSES
        angle_list = custom_prompts.get("ANGLES", DEFAULT_ANGLES) if custom_prompts else DEFAULT_ANGLES
        outfit_list = custom_prompts.get("OUTFITS", DEFAULT_OUTFITS) if custom_prompts else DEFAULT_OUTFITS
        bg_list = custom_prompts.get("BACKGROUNDS", DEFAULT_BACKGROUNDS) if custom_prompts else DEFAULT_BACKGROUNDS
        light_list = custom_prompts.get("LIGHTING", DEFAULT_LIGHTING) if custom_prompts else DEFAULT_LIGHTING

        selected = []
        for i in range(total):
            shot = self._pick_shot_type(shot_list, rng)
            pose = self._pick_pose(shot, pose_list, rng)
            angle = str(rng.choice(angle_list))
            expr = self._pick_expression(shot, angle, rng)
            outfit = str(rng.choice(outfit_list))
            bg = str(rng.choice(bg_list))
            light = str(rng.choice(light_list))

            # Resolve {a|b|c} alternations and {colorN}-style named variables.
            # Each field is resolved independently so a {color1}/{color2} pair
            # inside one field (e.g. outfit) is guaranteed to be picked
            # independently, not forced to match.
            shot = self._resolve_wildcards(shot, rng)
            pose = self._resolve_wildcards(pose, rng)
            angle = self._resolve_wildcards(angle, rng)
            expr = self._resolve_wildcards(expr, rng)
            outfit = self._resolve_wildcards(outfit, rng)
            bg = self._resolve_wildcards(bg, rng)
            light = self._resolve_wildcards(light, rng)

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
        trigger_word, character_desc, negative_prompt,
        seed, steps, cfg, width, height,
        sampler_name, scheduler, total_images,
        output_subfolder, save_metadata_json, save_outputs=False, preview_mode=True,
        prompt_config=None,
    ):
        import comfy.samplers
        import comfy.sample

        active_model = model

        # Where to write files if the user wants them kept permanently.
        output_dir = os.path.join(
            folder_paths.get_output_directory(), output_subfolder
        )
        # Where to write files for on-node preview only (ComfyUI cleans this up itself).
        preview_dir = os.path.join(
            folder_paths.get_temp_directory(), output_subfolder
        )

        if save_outputs:
            os.makedirs(output_dir, exist_ok=True)
        if preview_mode:
            os.makedirs(preview_dir, exist_ok=True)

        combos = self._build_prompt_matrix(total_images, user_seed=seed, custom_prompts=prompt_config)
        metadata_entries = []
        ui_images = []
        all_decoded_imgs = []
        report_lines = [
            f"Trigger word : {trigger_word}",
            f"Description  : {character_desc}",
            f"Negative     : {negative_prompt}",
            f"Generating {total_images} images → {output_dir}\n",
        ]

        # Use the node-level negative prompt (editable in UI), encode once
        neg_tokens = clip.tokenize(negative_prompt)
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

            # Filename (always computed for report, only written if save_outputs=True)
            shot_tag = combo[0].split()[0]
            pose_tag = combo[1].replace(" ", "_")[:20]
            angle_tag = combo[2].replace(" ", "_")[:12]
            fname = f"{idx:04d}_{shot_tag}_{pose_tag}_{angle_tag}.png"

            if save_outputs or preview_mode:
                img_np = imgs[0].cpu().numpy()
                img_np = (img_np * 255).clip(0, 255).astype(np.uint8)
                pil_img = Image.fromarray(img_np)

            if save_outputs:
                fpath = os.path.join(output_dir, fname)
                pil_img.save(fpath)
                if preview_mode:
                    # Already saved permanently - point the preview at that file
                    # instead of writing it twice.
                    ui_images.append({
                        "filename": fname,
                        "subfolder": output_subfolder,
                        "type": "output",
                    })
            elif preview_mode:
                # Preview-only: write to the temp dir so ComfyUI can show a
                # thumbnail without anything being kept permanently on disk.
                ppath = os.path.join(preview_dir, fname)
                pil_img.save(ppath)
                ui_images.append({
                    "filename": fname,
                    "subfolder": output_subfolder,
                    "type": "temp",
                })

            entry = {
                "file": fname,
                "prompt": prompt_text,
                "trigger_word": trigger_word,
                "negative": negative_prompt,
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

        # Save outputs only when save_outputs is enabled
        if save_outputs:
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

            report_lines.append(f"\nSaved {total_images} images + captions → {output_dir}")
        else:
            report_lines.append("\n[Preview only — save_outputs is OFF, nothing written to disk.]")

        report_lines.append("\nDone.")
        report = "\n".join(report_lines)
        print(report)

        # Concatenate generated images into a single batch tensor for output
        out_image_batch = torch.cat(all_decoded_imgs, dim=0) if all_decoded_imgs else torch.zeros((1, 64, 64, 3))

        ret_dict = {
            "ui": {"images": ui_images},  # already empty unless preview_mode is on
            "result": (report, out_image_batch),
        }
        return ret_dict