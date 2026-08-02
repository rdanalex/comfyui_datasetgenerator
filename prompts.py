# No trigger word here anymore — it's a node input now.

SHOT_TYPES = [
    "extreme close-up portrait of the face",
    "close-up shot from shoulders up",
    "medium shot from waist up",
    "medium-full shot from knees up",
    "full-body shot head to toe",
    "wide shot with environment context",
]

POSES = [
    "standing straight facing camera",
    "standing with arms crossed",
    "standing with hands on hips",
    "sitting on a chair",
    "sitting cross-legged on the ground",
    "walking forward mid-stride",
    "leaning against a wall",
    "looking over shoulder",
    "arms raised above head",
    "crouching down",
    "jumping in the air",
    "lying down on back",
    "profile stance side view",
    "back turned to camera",
    "three-quarter turn pose",
    "dynamic action pose",
    "relaxed casual stance",
]

ANGLES = [
    "front view",
    "slight left angle",
    "slight right angle",
    "left profile",
    "right profile",
    "low angle looking up",
    "high angle looking down",
    "eye-level straight on",
]

EXPRESSION_CATEGORIES = {
    "neutral": {
        "weight": 0.50,
        "items": [
            "neutral expression",
            "calm contemplative look",
            "serious determined look",
        ],
    },
    "smiling": {
        "weight": 0.30,
        "items": [
            "smiling warmly",
            "smiling with teeth",
            "laughing joyfully",
            "gentle subtle smile",
            "lips apart soft smile",
        ],
    },
    "expressive": {
        "weight": 0.20,
        "items": [
            "surprised expression",
            "thinking face",
            "blowing a kiss",
            "angry face",
            "sad face",
            "scared face",
            "disgusted face",
            "horrified face",
        ],
    },
}


OUTFITS = [
    "wearing a casual t-shirt and jeans",
    "wearing a cozy knit sweater",
    "wearing a denim jacket over a shirt",
    "wearing a casual hoodie and sweatpants",
    "wearing a stylish leather jacket",
    "wearing a simple tank top and casual trousers",
    "wearing a button-up casual shirt",
    "wearing a summer sundress",
    "wearing a athletic sports top and leggings",
    "wearing a trench coat",
    # Wildcard syntax demo:
    #   {a|b|c}   -> picks one option at random each time
    #   {color1}  -> random color from VARIABLE_POOLS["color"], independent
    #                per distinct number, but reused if the same {colorN}
    #                appears again later in this same line
    "wearing a {color1} ribbed tank top paired with {color2} {shorts|denims|jeans|skirt}",
]

# Named variable pools, referenced in any prompts.py list (or DatasetPromptConfig
# text box) via {name} or {nameN}, e.g. {color1}, {color2}, {color17}.
# Add more pools here (e.g. "fabric", "pattern") and reference them the same way.
VARIABLE_POOLS = {
    "color": [
        "red", "blue", "black", "white", "pink", "yellow", "green",
        "purple", "orange", "beige", "grey", "navy blue", "teal",
        "maroon", "lavender", "mint green", "burgundy", "mustard yellow",
        "cream", "brown",
    ],
}


BACKGROUNDS = [
    "plain white studio background",
    "plain grey studio background",
    "soft gradient studio backdrop",
    "outdoor natural daylight",
    "urban city street",
    "indoor room with soft lighting",
    "park with greenery",
    "minimalist interior",
]

LIGHTING = [
    "soft even studio lighting",
    "dramatic side lighting",
    "golden hour warm light",
    "overcast diffused light",
    "backlit rim lighting",
]

QUALITY_SUFFIX = (
    "highly detailed, sharp focus, professional photography, "
    "8k uhd, consistent character design, anatomically correct"
)

NEGATIVE_PROMPT = (
    # style lock (keep photoreal, not stylized/rendered)
    "anime, cartoon, painting, drawing, sketch, illustration, cgi, 3d render, digital art, "
    # anatomy defects
    "deformed, mutated, disfigured, bad anatomy, bad proportions, malformed limbs, "
    "extra limbs, missing limbs, extra arms, extra legs, extra fingers, missing fingers, "
    "fused fingers, too many fingers, bad hands, mutated hands, "
    "poorly drawn face, distorted face, face warp, cloned face, asymmetrical face, "
    "uncanny valley, extra breast, extra nipple, deformed nipple, uneven breasts, uneven nipples, "
    # resolution / quality
    "lowres, blurry, low quality, worst quality, jpeg artifacts, pixelation, "
    "overexposed, underexposed, oversaturated, "
    # teeth
    "bad teeth, crooked teeth, misaligned teeth, yellow teeth, deformed teeth, "
    "unnatural smile, plastic teeth, "
    # "AI skin" tells
    "plastic skin, waxy skin, doll skin, airbrushed skin, over-smoothed skin, "
    "beauty filter, fake pore patterns, overprocessed skin, "
    # misc
    "watermark, text, signature, logo, cropped, out of frame, duplicate, morbid, mutilated, nudity"
)

# Opt-in addon, NOT included in NEGATIVE_PROMPT by default. These are body-type /
# grooming preferences rather than generation defects — whether they belong depends
# on the character you're building, so append this to the node's negative_prompt
# field yourself when it's actually relevant, e.g.:
#   negative_prompt = NEGATIVE_PROMPT + ", " + NEGATIVE_PROMPT_GROOMING_STRICT
NEGATIVE_PROMPT_GROOMING_STRICT = (
    "beard, stubble, mustache, goatee, facial hair, armpit hair, sideburns, "
    "fat, chubby, overweight, saggy breasts, small breasts, flat chest, "
    "masculine, muscular man"
)