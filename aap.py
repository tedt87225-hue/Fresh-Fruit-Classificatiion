#%%
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
#%%
# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Fruit Classification App",
    layout="centered"
)

st.title("Fresh vs Spoilt Fruit Classification App")
st.write("Drag and drop a fruit image to detect whether it is fresh or spoilt.")

# -----------------------------
# LOAD CLASS NAMES
# -----------------------------
with open("class_names.txt", "r") as f:
    class_names = [line.strip() for line in f.readlines()]

num_classes = len(class_names)

# -----------------------------
# IMAGE TRANSFORM
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


#%%
# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource

def load_model():

    model = models.resnet50(pretrained=False)

    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    model.load_state_dict(
        torch.load(
            "best_resnet50_model.pth",
            map_location=torch.device("cpu")
        )
     )

    model.eval()

    return model

model = load_model()

#%%
# FILE UPLOADER
# -----------------------------
uploaded_file = st.file_uploader(
    "Drag and drop an image here",
    type=["jpg", "jpeg", "png"]
)

# -----------------------------
# PREDICTION
# -----------------------------
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    input_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(input_tensor)

        _, predicted = torch.max(outputs, 1)

    predicted_class = class_names[predicted.item()]
    predicted_class = predicted_class.replace("F_", "Fresh ")
    predicted_class = predicted_class.replace("S_", "Spoilt ")
    predicted_class = predicted_class.replace("_", " ")
    st.success(f"It is a {predicted_class}")
