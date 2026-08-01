from .dataset_generator import CharacterDatasetGenerator, DatasetPromptConfig

NODE_CLASS_MAPPINGS = {
    "CharacterDatasetGenerator": CharacterDatasetGenerator,
    "DatasetPromptConfig": DatasetPromptConfig,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CharacterDatasetGenerator": "Character Dataset Generator",
    "DatasetPromptConfig": "Dataset Prompt Config",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]