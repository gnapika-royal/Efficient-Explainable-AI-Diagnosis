const imageInput = document.querySelector("#image-input");
const dropArea = document.querySelector("#drop-area");
const imagePreview = document.querySelector("#image-preview");
const dropTitle = document.querySelector("#drop-title");
const dropSubtitle = document.querySelector("#drop-subtitle");
const analyzeButton = document.querySelector("#analyze-button");
const removeButton = document.querySelector("#remove-button");
const resultContent = document.querySelector("#result-content");
const modelStatus = document.querySelector("#model-status");
const maxImageBytes = 10 * 1024 * 1024;
let selectedImage = null;
let previewUrl = null;

function showError(message) {
  resultContent.replaceChildren();
  const error = document.createElement("p");
  error.className = "error-message";
  error.textContent = message;
  resultContent.append(error);
}

function chooseImage(file) {
  if (!file) return;
  const allowedTypes = ["image/jpeg", "image/png", "image/webp"];
  if (!allowedTypes.includes(file.type)) {
    clearImage();
    showError("Choose a JPEG, PNG, or WebP image.");
    return;
  }
  if (file.size > maxImageBytes) {
    clearImage();
    showError("Image must be 10 MB or smaller.");
    return;
  }
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  selectedImage = file;
  previewUrl = URL.createObjectURL(file);
  imagePreview.src = previewUrl;
  imagePreview.hidden = false;
  dropArea.classList.add("has-image");
  dropTitle.hidden = true;
  dropSubtitle.hidden = true;
  dropArea.querySelector(".upload-icon").hidden = true;
  analyzeButton.disabled = false;
  removeButton.hidden = false;
  resultContent.innerHTML = '<div class="empty-state"><span class="result-placeholder" aria-hidden="true">✳</span><p>Your result will appear here</p><span>Ready to analyze the selected image.</span></div>';
}

function clearImage() {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  selectedImage = null;
  imageInput.value = "";
  imagePreview.removeAttribute("src");
  imagePreview.hidden = true;
  dropArea.classList.remove("has-image");
  dropTitle.hidden = false;
  dropSubtitle.hidden = false;
  dropArea.querySelector(".upload-icon").hidden = false;
  analyzeButton.disabled = true;
  removeButton.hidden = true;
  resultContent.innerHTML = '<div class="empty-state"><span class="result-placeholder" aria-hidden="true">✳</span><p>Your result will appear here</p><span>Select an image to begin.</span></div>';
}

function renderResult(data) {
  resultContent.replaceChildren();
  const card = document.createElement("div");
  card.className = "result-card";

  const caption = document.createElement("p");
  caption.className = "result-caption";
  caption.textContent = "Model output";
  const label = document.createElement("h3");
  label.className = "result-label";
  label.textContent = data.label;
  card.append(caption, label);

  if (typeof data.confidence === "number") {
    const confidence = document.createElement("p");
    confidence.className = "confidence";
    confidence.textContent = `Model-reported confidence: ${(data.confidence * 100).toFixed(1)}%`;
    card.append(confidence);
  }

  const explanationTitle = document.createElement("h4");
  explanationTitle.className = "explanation-title";
  explanationTitle.textContent = "Explainability";
  card.append(explanationTitle);

  if (data.explanation_image) {
    const explanation = document.createElement("img");
    explanation.className = "explanation-image";
    explanation.alt = "Explainability visualization returned by the model";
    explanation.src = `data:image/png;base64,${data.explanation_image}`;
    card.append(explanation);
  } else {
    const missing = document.createElement("p");
    missing.className = "explanation-missing";
    missing.textContent = "No explainability visualization was provided by the model.";
    card.append(missing);
  }
  resultContent.append(card);
}

imageInput.addEventListener("change", () => chooseImage(imageInput.files[0]));
removeButton.addEventListener("click", clearImage);

dropArea.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropArea.classList.add("dragging");
});
dropArea.addEventListener("dragleave", () => dropArea.classList.remove("dragging"));
dropArea.addEventListener("drop", (event) => {
  event.preventDefault();
  dropArea.classList.remove("dragging");
  chooseImage(event.dataTransfer.files[0]);
});

analyzeButton.addEventListener("click", async () => {
  if (!selectedImage) return;
  analyzeButton.disabled = true;
  resultContent.innerHTML = '<p class="loading">Analyzing image…</p>';
  const body = new FormData();
  body.append("image", selectedImage);
  try {
    const response = await fetch("/api/predict", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The analysis request failed.");
    renderResult(data);
  } catch (error) {
    showError(error.message || "Unable to contact the model service.");
  } finally {
    analyzeButton.disabled = false;
  }
});

fetch("/api/status")
  .then((response) => response.json())
  .then((data) => {
    modelStatus.textContent = data.model_configured
      ? "Model integration configured — validate before use"
      : "No trained model connected";
  })
  .catch(() => {
    modelStatus.textContent = "Model integration status unavailable";
  });
