from .dataset_generator import CharacterDatasetGenerator

NODE_CLASS_MAPPINGS = {
    "CharacterDatasetGenerator": CharacterDatasetGenerator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CharacterDatasetGenerator": "Character Dataset Generator",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]