import gdown
import zipfile
import os

file_id = "13I3turs9mSTZ0lP_7AdtU1S82UerQpir"
# Descargar en el directorio actual
gdown.download(
    id=file_id,
    output="dataset.zip",
    quiet=False
)

# Extraer en el directorio actual
with zipfile.ZipFile("dataset.zip", "r") as zip_ref:
    zip_ref.extractall(".")
os.remove("dataset.zip")
