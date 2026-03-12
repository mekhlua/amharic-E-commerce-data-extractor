import shap
import torch
from transformers import pipeline
import pandas as pd

# 1. Load your newly trained model
# Point this to the folder created by your train.py
model_path = "./models/final_amharic_ner" 

# 2. Create a "Pipeline" (A high-level tool to use the model)
nlp_ner = pipeline(
    "ner", 
    model=model_path, 
    tokenizer=model_path,
    aggregation_strategy="simple" # This merges "Addis" + "Ababa" into one Location
)

# 3. Define a sample Amharic message to test
test_text = "ይህ ጫማ ዋጋው 2500 ብር ነው ቦሌ ይገኛል"

# 4. Use SHAP to explain the prediction
# SHAP works by "blanking out" words to see how the prediction changes
explainer = shap.Explainer(nlp_ner)
shap_values = explainer([test_text])

# 5. Visualize (This opens a beautiful interactive heatmap in your browser/notebook)
shap.plots.text(shap_values)