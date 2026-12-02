# PhenoView

A local, privacy-preserving platform for no-code exploration of phenotype datasets.

## Abstract

PhenoView is a lightweight, browser-based application for exploring high-dimensional phenotype datasets. Running entirely on the user’s own computer, it requires no programming expertise, no cloud upload, and no commercial software licenses, making phenotype data exploration accessible while preserving data privacy. From a single tidy CSV file, PhenoView provides integrated visualization, dimensionality reduction, correlation analysis, statistical testing, hierarchical clustering, and publication-ready figure export.

**Authors:** Ke Xu, Jesus Maria Gomez-Salinero  
Weill Cornell Medicine

## Installation

### 1. Download PhenoView

Open https://github.com/xuke-22/PhenoView in your browser. The application source code is available in `phenoview.py`.

To download the application, click the green **Code** button and select **Download ZIP**. Extract the ZIP file to a folder on your computer. Keep `phenoview.py`, `phenoview_logo.png`, and `requirements.txt` in the same folder.

You do not need a GitHub account or Git to download and run PhenoView.

### 2. Install Python

PhenoView was tested with Python 3.13. Download the appropriate installer from https://www.python.org/downloads/ and follow the installation instructions.

On Windows, tick the **Add Python to PATH** checkbox in the installer before starting the installation.

### 3. Open the application folder in a terminal

On Windows, open the extracted folder in File Explorer, right-click an empty area, and select **Open in Terminal**.

On macOS, open **Terminal** from Applications → Utilities. Type `cd` followed by a space, drag the extracted PhenoView folder into the Terminal window, and press Enter.

The terminal should now be working in the folder containing `phenoview.py` and `requirements.txt`.

### 4. Install Streamlit and the other required packages

Run the commands for your operating system below. These commands create a separate Python environment for PhenoView and install Streamlit together with the other packages listed in `requirements.txt`.

**Windows**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS**

```bash
python3.13 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

An internet connection is required for this installation step.

For SVG export with Kaleido v1 must also be installed on the computer.

## Running PhenoView

From the same application folder, run the command for your operating system.

**Windows**

```powershell
.\.venv\Scripts\python.exe -m streamlit run phenoview.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

**macOS**

```bash
./.venv/bin/python -m streamlit run phenoview.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Keep the terminal window open while using PhenoView. If the interface does not open automatically, enter `http://127.0.0.1:8501` in your browser.

To try the application, use the CSV upload control to select `Test_dataset1.csv` from the downloaded folder. Select `Sample` as the sample ID column, `Genotype` as the group column, and `(none)` as the Condition column. You can also use the navigation menu to explore the data.

### Stopping PhenoView

Click the terminal window or tab where PhenoView is running. Hold down the **Control** key and press **C**. This is a keyboard shortcut; do not type “Ctrl+C” as text. On macOS, use **Control**, not **Command**.

You can then close the browser tab.

### Starting PhenoView again

Open the application folder in a terminal as described in Step 3, then run the launch command for your operating system shown above.

On macOS, this means opening Terminal, typing `cd` followed by a space, dragging the PhenoView application folder into the window, and pressing Enter. Then run:

```bash
./.venv/bin/python -m streamlit run phenoview.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

If you previously completed the installation in this folder, you do not need to create the environment or install the packages again.

## Local data processing and privacy

When PhenoView is started using the commands above, the application runs on your computer and accepts connections only from that computer. The browser interface connects to this local application.

Selecting a CSV through the upload control transfers it from the browser to the PhenoView process on the same computer. The application code does not send the dataset to an external analysis service. The launch command also disables Streamlit usage-statistics collection. Once installation is complete, routine local analysis does not require an internet connection.

## Input Data Format

PhenoView expects a tidy CSV file where:
- each row represents one sample
- columns contain metadata or numeric features
- at least one column should define the group variable
- an optional Condition column can represent treatments
- an optional PairID column can define matched or paired samples for paired visualization and statistical analysis

Example structure:

| SampleID | Group | Condition | PairID | Feature1 | Feature2 |
|----------|------|-----------|--------|----------|----------|
| S1 | Control | Untreated | 1 | 1.2 | 5.4 |
| S2 | ERG/FLI1 | Untreated | 1 | 1.8 | 4.9 |
| S3 | Control | IL1/TNFa | 2 | 1.5 | 5.1 |
| S4 | ERG/FLI1 | IL1/TNFa | 2 | 2.0 | 4.7 |

If no Condition column is provided, analyses are performed using the Group variable only.

If no PairID column is present, paired visualization and paired statistical options are not shown.

## Main Features

PhenoView provides several integrated analysis views:
- Data preview and dataset validation
- PCA and UMAP dimensionality reduction
- Sample–sample and feature–feature correlation heatmaps
- Interactive plots (dot, bar, violin)
- Welch's t-test
- Optional Benjamini–Hochberg correction
- Optional paired analysis using PairID
- Z-scored heatmaps with hierarchical clustering
- Publication-ready PNG and SVG export
- Dynamic sample filtering
- Local, privacy-preserving analysis

## Dependencies

Main Python packages used:
•	streamlit
•	plotly
•	kaleido
•	pandas
•	numpy
•	scipy
•	scikit-learn
•	umap-learn
•	pillow

## Maintenance

PhenoView is maintained through its GitHub repository.

- Compatibility updates will be provided as needed when Python, Streamlit, or other dependencies change.
- Bug reports and compatibility issues can be submitted through GitHub Issues.

### Updating PhenoView

1. Download the latest version from the GitHub repository.
3. Update or reinstall the required packages.
4. Restart PhenoView and verify that the example datasets can be loaded successfully.
   
## Citation

If you use **PhenoView** in your research, please cite:

Xu K., Gomez-Salinero J.M.  
PhenoView: a local, privacy-preserving platform for no-code exploration of phenotype datasets.

## License

This project is licensed under the MIT License. See the LICENSE file for details.
