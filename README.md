# Plant Disease Classifier

An image classification project built with TensorFlow/Keras and a MobileNetV2 backbone. The repository includes the training notebook, saved model files, class labels, and a command-line prediction script.

The label file contains 39 output labels. It currently includes an entry named `logs`, so audit the label mapping before describing the model as covering 39 plant diseases.

## Repository contents

- `plant_disease_notebook.ipynb`: training workflow and result plots
- `Model/plant_disease_model_final.keras`: default inference model
- `Model/plant_model_best.keras`: alternate saved model
- `class_names.json`: output index to label mapping
- `inference.py`: image prediction CLI
- `test_leaf.jpg`: example input image

## Reported training results

The existing training artifacts report approximately **95.8% validation accuracy** and **0.12 validation loss**. These are results from the notebook run; they are not an independent test-set or external benchmark. See the plots under `Result/` and rerun the notebook to reproduce them.

## Run inference

Use Python with the dependencies in `requirements.txt`:

```bash
git clone https://github.com/aayushraman07/Plant-Disease-Classifier.git
cd Plant-Disease-Classifier
python -m pip install -r requirements.txt
python inference.py test_leaf.jpg --no-show
```

By default, the script loads `Model/plant_disease_model_final.keras` and `class_names.json` relative to the repository. You can provide different files:

```bash
python inference.py path/to/leaf.jpg --model Model/plant_model_best.keras --classes class_names.json
```

Omit `--no-show` to display the input image with its predicted label and confidence.

## Training notebook

Open `plant_disease_notebook.ipynb` in Jupyter and run its cells in order. The notebook uses KaggleHub to access its dataset, which may require Kaggle credentials and acceptance of the dataset’s terms.