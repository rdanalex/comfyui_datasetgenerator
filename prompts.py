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
]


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
    "deformed, blurry, low quality, extra limbs, extra fingers, "
    "mutated hands, bad anatomy, watermark, text, signature, "
    "cropped, out of frame, duplicate, morbid, mutilated, nudity"
)