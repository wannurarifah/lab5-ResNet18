import streamlit as st
import torch
import pandas as pd
from torchvision import models
from PIL import Image, UnidentifiedImageError

# STEP 1: Configure the Streamlit page
st.set_page_config(
    page_title="ResNet18 Image Classification",
    page_icon="🖼️",
    layout="wide"
)

st.title("Computer Vision - Image Classification")
st.write(
    "Upload an image to classify it using a pre-trained ResNet18 model. "
    "The application displays the Top-5 predictions and their probabilities."
)

# STEP 2: Import required libraries

# STEP 3: Configure CPU-only execution
DEVICE = torch.device("cpu")
st.info("Model inference is running on the CPU.")

# STEP 4: Load the pre-trained ResNet18 model
@st.cache_resource
def load_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model = model.to(DEVICE)
    model.eval()
    return model, weights

model, weights = load_model()

# STEP 5: Apply recommended image preprocessing
preprocess = weights.transforms()
class_names = weights.meta["categories"]

# STEP 6: Create the image upload interface
uploaded_file = st.file_uploader(
    "Upload an image (JPG, JPEG or PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:
    st.info("Please upload an image to start classification.")

else:
    try:
        # Open the uploaded image inside the upload condition.
        # This ensures that 'image' exists before it is displayed.
        image = Image.open(uploaded_file).convert("RGB")

        # STEP 7: Convert image to tensor and perform inference
        input_tensor = preprocess(image)
        input_batch = input_tensor.unsqueeze(0).to(DEVICE)

        with torch.inference_mode():
            outputs = model(input_batch)

            # STEP 8: Apply Softmax and obtain Top-5 predictions
            probabilities = torch.softmax(outputs[0], dim=0)
            top5_probabilities, top5_indices = torch.topk(
                probabilities, k=5
            )

        prediction_data = []

        for rank in range(5):
            class_index = top5_indices[rank].item()
            class_name = class_names[class_index]
            probability = top5_probabilities[rank].item()

            prediction_data.append({
                "Rank": rank + 1,
                "Predicted Class": class_name,
                "Probability": probability,
                "Probability (%)": probability * 100
            })

        results_df = pd.DataFrame(prediction_data)

        # Prepare the display table.
        display_df = results_df[
            ["Rank", "Predicted Class", "Probability (%)"]
        ].copy()

        display_df["Probability (%)"] = display_df[
            "Probability (%)"
        ].map(lambda value: f"{value:.2f}%")

        # STEP 9: Display image and results side by side.
        st.subheader("Image and Classification Results")

        image_column, results_column = st.columns(
            [1, 1.15],
            gap="large"
        )

        with image_column:
            st.image(
                image,
                caption="Image submitted for classification",
                width="stretch"
            )

        with results_column:
            st.subheader("Top-5 Prediction Results")
            st.dataframe(
                display_df,
                hide_index=True,
                width="stretch"
            )

            best_class = prediction_data[0]["Predicted Class"]
            best_probability = prediction_data[0]["Probability"]

            st.success(
                f"Most likely prediction: {best_class} "
                f"({best_probability:.2%})"
            )

        # Display the probability chart below both columns.
        st.subheader("Prediction Probability Bar Chart")

        chart_df = results_df[
            ["Predicted Class", "Probability"]
        ].set_index("Predicted Class")

        st.bar_chart(
            chart_df,
            width="stretch"
        )

    except (UnidentifiedImageError, OSError):
        st.error(
            "Unable to open the uploaded file. "
            "Please upload a valid JPG, JPEG or PNG image."
        )

    except RuntimeError as error:
        st.error(f"An error occurred during model inference: {error}")