import io
import time
import zipfile
import platform
import urllib.request
import torch
import pennylane as qml
import sklearn
import pandas as pd
import numpy as np

FEATURE_NAMES = [
    "SpMax_L", "J_Dz(e)", "nHM", "F01[N-N]", "F04[C-N]", "NssssC", "nCb-",
    "C%", "nCp", "nO", "F03[C-N]", "SdssC", "HyWi_B(m)", "LOC", "SM6_L",
    "F03[C-O]", "Me", "Mi", "nN-N", "nArNO2", "nCRX3", "SpPosA_B(p)", "nCIR",
    "B01[C-Br]", "B03[C-Cl]", "N-073", "SpMax_A", "Psi_i_1d", "B04[C-Br]",
    "SdO", "TI2_L", "nCrt", "C-026", "F02[C-N]", "nHDon", "SpMax_B(m)",
    "Psi_i_A", "nN", "SM6_B(m)", "nArCOOR", "nX"
]

print("=== 1. ENVIRONMENT & HARDWARE ===")
print(f"Python:       {platform.python_version()}")
print(f"PyTorch:      {torch.__version__}")
print(f"CUDA avail.:  {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU:          {torch.cuda.get_device_name(0)}")
print(f"PennyLane:    {qml.__version__}")
print(f"scikit-learn: {sklearn.__version__}")

print("\n=== 2. DATASET DOWNLOAD & VERIFICATION (UCI ID 254) ===")
uci_zip_url = "https://archive.ics.uci.edu/static/public/254/qsar+biodegradation.zip"
try:
    with urllib.request.urlopen(uci_zip_url, timeout=30) as resp:
        zf = zipfile.ZipFile(io.BytesIO(resp.read()))
        with zf.open("biodeg.csv") as f:
            df = pd.read_csv(f, sep=";", header=None, names=FEATURE_NAMES + ["experimental_class"])
    source_used = "UCI Official Archive (biodeg.csv)"
except Exception as e:
    print(f"UCI direct download failed ({e}). Falling back to OpenML (id=1494)...")
    from sklearn.datasets import fetch_openml
    oml = fetch_openml(data_id=1494, as_frame=True, parser="auto")
    df = oml.data.copy()
    df.columns = FEATURE_NAMES
    # OpenML encodes 1 -> NRB, 2 -> RB
    df["experimental_class"] = oml.target.map({"1": "NRB", "2": "RB"})
    source_used = "OpenML mirror (id=1494, UCI QSAR Biodegradation)"

print(f"Source:       {source_used}")
print(f"Shape:        {df.shape}")
print(f"Missing vals: {df.isna().sum().sum()}")
print(f"Duplicates:   {df.duplicated().sum()}")
print(f"Class counts:\n{df['experimental_class'].value_counts()}")

df.to_csv("data/qsar_biodegradation.csv", index=False)
print("Saved local copy to: data/qsar_biodegradation.csv")

print("\n=== 3. SIMULATION BENCHMARK (default.qubit + backprop, batch=32, L=3) ===")
for n_qubits in [4, 6, 8]:
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0))

    n_layers = 3
    x_batch = torch.randn((32, n_qubits), dtype=torch.float64)
    w = torch.randn((n_layers, n_qubits, 3), dtype=torch.float64, requires_grad=True)

    # Warm-up
    out = circuit(x_batch, w).mean()
    out.backward()
    w.grad.zero_()

    # Timed runs (10 steps)
    t0 = time.perf_counter()
    for _ in range(10):
        out = circuit(x_batch, w).mean()
        out.backward()
        w.grad.zero_()
    dt = (time.perf_counter() - t0) / 10
    print(f"n_qubits={n_qubits} (L={n_layers}, batch=32): {dt*1000:.2f} ms / step")