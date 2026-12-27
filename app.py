"""Skin to Slide: Streamlit demo for the two cancer classifiers trained in skin_to_slide.ipynb.

For learning and research only. Not a diagnostic tool.
"""
from pathlib import Path

import numpy as np
import streamlit as st
import timm
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image, ImageDraw

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "output" / "models"
EXAMPLE_DIR = ROOT / "demo_examples"

DX_NAMES = {
    "nv": "Melanocytic nevus (mole)",
    "mel": "Melanoma",
    "bkl": "Benign keratosis",
    "bcc": "Basal cell carcinoma",
    "akiec": "Actinic keratosis / Bowen's disease",
    "vasc": "Vascular lesion",
    "df": "Dermatofibroma",
}
CLASSES = list(DX_NAMES)
MALIGNANT = ["mel", "bcc", "akiec"]
CACHE, CROP, PATCH = 256, 224, 96

# Thresholds set on each validation set for 90% specificity (notebook Section 10)
SKIN_THRESHOLD = 0.624
TISSUE_THRESHOLD = 0.094

EXAMPLE_NOTES = {
    "skin_melanoma": "True label: **melanoma** (biopsy-confirmed). A correct call from the test set.",
    "skin_mole": "True label: **mole** (melanocytic nevus). One of the 99 test-set moles the model called melanoma: "
                 "a confident false alarm, shown on purpose.",
    "tissue_cancer": "True label: **cancer** (tumor in the center). A correct call, but Grad-CAM points outside the box.",
    "tissue_border_only": "True label: **no cancer**. Tumor appears only in the border, which the label rule ignores. "
                          "The model called 47% of such test patches cancer.",
}

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@st.cache_resource
def load_models():
    skin = timm.create_model("efficientnet_b0", pretrained=False, num_classes=len(CLASSES))
    skin.load_state_dict(torch.load(MODEL_DIR / "ham_effb0_weighted.pt", map_location="cpu"))
    tissue = timm.create_model("efficientnet_b0", pretrained=False, num_classes=2)
    tissue.load_state_dict(torch.load(MODEL_DIR / "pcam_effb0.pt", map_location="cpu"))
    return skin.eval(), tissue.eval()


def to_tensor(img):
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1).unsqueeze(0)
    return (x - MEAN) / STD


def grad_cam(model, layer, x, target):
    """Grad-CAM for one image: channel weights = mean gradient, then ReLU, upsample and scale to 0..1."""
    store = {}
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    try:
        x = x.clone().requires_grad_(True)
        logits = model(x)
        model.zero_grad()
        logits[0, target].backward()
        w = store["grad"].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * store["act"]).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
    finally:
        h1.remove()
        h2.remove()
    return cam.detach().numpy(), torch.softmax(logits, 1)[0].detach().numpy()


def overlay(img, cam):
    heat = colormaps["jet"](cam)[..., :3]
    return (0.6 * np.asarray(img) / 255 + 0.4 * heat).clip(0, 1)


def pick_image(kind, key):
    examples = sorted(EXAMPLE_DIR.glob(f"{kind}_*"))
    choice = st.radio("Choose an example or upload your own", ["Upload"] + [p.name for p in examples],
                      horizontal=True, key=f"{key}_choice")
    if choice == "Upload":
        up = st.file_uploader("Image file", type=["jpg", "jpeg", "png"], key=f"{key}_upload")
        return Image.open(up).convert("RGB") if up else None
    note = next((v for k, v in EXAMPLE_NOTES.items() if choice.startswith(k)), None)
    if note:
        st.info(note)
    return Image.open(EXAMPLE_DIR / choice).convert("RGB")


st.set_page_config(page_title="Skin to Slide", page_icon="🔬", layout="wide")
st.title("🔬 Skin to Slide: cancer classification at two scales")
st.caption("EfficientNet-B0 models fine-tuned on HAM10000 (dermoscopy) and PatchCamelyon (lymph node tissue), "
           "with Grad-CAM showing where each model looked.")
st.warning("For learning and research only. Not a diagnostic tool. Do not use it to make medical decisions.")

skin_model, tissue_model = load_models()
tab_skin, tab_tissue = st.tabs(["Skin photo (dermoscopy)", "Tissue patch (H&E)"])

with tab_skin:
    img = pick_image("skin", "skin")
    if img is not None:
        img = img.resize((CACHE, CACHE), Image.BILINEAR)
        o = (CACHE - CROP) // 2
        img = img.crop((o, o, o + CROP, o + CROP))
        x = to_tensor(img)
        _, probs = grad_cam(skin_model, skin_model.bn2, x, 0)
        top = int(probs.argmax())
        cam, _ = grad_cam(skin_model, skin_model.bn2, x, top)
        p_mal = float(sum(probs[CLASSES.index(c)] for c in MALIGNANT))

        c1, c2, c3 = st.columns(3)
        c1.image(img, caption="Input (center 224 x 224)", use_container_width=True)
        c2.image(overlay(img, cam), caption=f"Grad-CAM for '{DX_NAMES[CLASSES[top]]}'", use_container_width=True)
        with c3:
            st.metric("Top prediction", DX_NAMES[CLASSES[top]], f"{probs[top]:.1%}")
            st.metric("Malignant or pre-malignant", f"{p_mal:.1%}",
                      "above screening threshold" if p_mal > SKIN_THRESHOLD else "below screening threshold",
                      delta_color="inverse")
            for i in np.argsort(probs)[::-1]:
                st.progress(float(probs[i]), text=f"{DX_NAMES[CLASSES[i]]}: {probs[i]:.1%}")
        st.caption(f"Screening threshold {SKIN_THRESHOLD} was set on the validation set for 90% specificity. "
                   "On the test set it gave 73.8% sensitivity.")

with tab_tissue:
    img = pick_image("tissue", "tissue")
    if img is not None:
        img = img.resize((PATCH, PATCH), Image.BILINEAR)
        cam, probs = grad_cam(tissue_model, tissue_model.blocks[4], to_tensor(img), 1)
        p = float(probs[1])
        shown = Image.fromarray((overlay(img, cam) * 255).astype(np.uint8)).resize((288, 288), Image.NEAREST)
        ImageDraw.Draw(shown).rectangle([96, 96, 191, 191], outline="white", width=2)

        c1, c2, c3 = st.columns(3)
        c1.image(img.resize((288, 288), Image.NEAREST), caption="Input (96 x 96 patch)", use_container_width=True)
        c2.image(shown, caption="Grad-CAM for 'cancer' (white box = label region)", use_container_width=True)
        with c3:
            st.metric("Probability of cancer", f"{p:.1%}",
                      "above screening threshold" if p > TISSUE_THRESHOLD else "below screening threshold",
                      delta_color="inverse")
            st.progress(p, text=f"cancer: {p:.1%}")
        st.caption(f"Screening threshold {TISSUE_THRESHOLD} was set on the validation set for 90% specificity. "
                   "A patch counts as cancer only if tumor lies in the white box; the model often reacts "
                   "to tumor outside it (see the README).")