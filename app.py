
import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from pathlib import Path

st.set_page_config(
    page_title="Brain Tumor AI",
    page_icon="🧠",
    layout="wide"
)

DEVICE = torch.device("cpu")
MODEL_PATH = Path(__file__).parent / "fast_cnn_best.pth"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

DISPLAY = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary"
}

class FastCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3,16,3,padding=1,bias=False),
            nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1,bias=False),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1,bias=False),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,96,3,padding=1,bias=False),
            nn.BatchNorm2d(96), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(96,4)
        )

    def forward(self,x):
        return self.classifier(self.features(x))

@st.cache_resource
def load_model():
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )
    net = FastCNN()
    net.load_state_dict(checkpoint["model_state_dict"])
    net.eval()
    return net

model = load_model()

transform = transforms.Compose([
    transforms.Resize((96,96)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3,[0.5]*3)
])

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#071426,#101d38);
}
.block-container {padding-top:2rem;}
.hero {
    background:linear-gradient(110deg,#12345c,#30245d);
    border:1px solid #397dcc;
    border-radius:20px;
    padding:28px;
    text-align:center;
    color:white;
    margin-bottom:25px;
}
.result {
    background:linear-gradient(135deg,#142e50,#20275c);
    padding:30px;
    border-radius:18px;
    border:1px solid #3988e8;
    text-align:center;
    color:white;
}
.result h2 {color:#79c9ff;font-size:32px;}
.score {font-size:38px;color:#54dfae;font-weight:800;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🧠 Brain Tumor Detection & Classification</h1>
<p>AI-Powered MRI External Testing Platform</p>
<p>Four-Class Classification</p>
</div>
""", unsafe_allow_html=True)

left,right = st.columns(2)

with left:
    st.subheader("📤 Upload Brain MRI")
    uploaded = st.file_uploader(
        "Upload JPG / JPEG / PNG",
        type=["jpg","jpeg","png"]
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image,use_container_width=True)
        analyze = st.button("🔍 ANALYZE MRI",type="primary",
                            use_container_width=True)
    else:
        image = None
        analyze = False
        st.info("Please upload a brain MRI image.")

with right:
    st.subheader("📊 AI Analysis Result")

    if analyze and image is not None:
        x = transform(image).unsqueeze(0)

        with torch.inference_mode():
            probabilities = torch.softmax(model(x),dim=1)[0]

        idx = int(probabilities.argmax())
        name = CLASSES[idx]
        prediction = DISPLAY[name]
        confidence = float(probabilities[idx])*100

        st.markdown(f"""
        <div class="result">
        <p>MOST LIKELY PREDICTION</p>
        <h2>{prediction}</h2>
        <p>MODEL CONFIDENCE</p>
        <div class="score">{confidence:.2f}%</div>
        </div>
        """,unsafe_allow_html=True)

        st.progress(confidence/100)

        st.download_button(
            "⬇ Download Report",
            f"Prediction: {prediction}\nConfidence: {confidence:.2f}%",
            file_name="MRI_Analysis_Report.txt"
        )

st.markdown("---")
st.caption("Brain Tumor AI | External Testing Platform")
