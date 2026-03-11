"""Interpretability helpers for NER models using SHAP/LIME."""


# Placeholder imports
try:
    import shap
    import lime
except ImportError:
    pass


def explain_instance(model, tokenizer, text):
    """Return explanation for a single text instance."""
    return None


if __name__ == '__main__':
    print('Add interpretability code here')
