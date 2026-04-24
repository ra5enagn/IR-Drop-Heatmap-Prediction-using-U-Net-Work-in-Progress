===========================================
IR DROP HEAT-MAP PREDICTION (PHASE 2) - README
===========================================

-------------------------------------------
🛠️ REQUIREMENTS
-------------------------------------------
Please install the required Python packages listed in the `requirements.txt` file before running the program.

Command to install:

    pip install -r requirements.txt

-------------------------------------------
📂 FILES INCLUDED
-------------------------------------------
- data_generation.py   : Reads SPICE files and voltage files to create current, PDN density, distance, and IR drop maps.
- training.py          : Uses the generated maps to train a U-Net model for IR drop prediction.
- inference.py         : Loads a trained model to predict IR drop maps for new SPICE netlists.
- model_local_l.pth    : Pre-trained U-Net model file ready for immediate inference.
- README.txt           : This file containing all instructions.
- requirements.txt     : Lists the required Python libraries.

-------------------------------------------
🚀 HOW TO RUN THE CODE
-------------------------------------------

1. Data Generation:

Generate feature maps and IR drop labels:

    python data_generation.py -spice_netlist <spice_folder> -voltage_file <voltage_folder> -output <output_folder>

Example:

    python data_generation.py -spice_netlist training_data/spice -voltage_file training_data/voltage -output generated_maps


2. Training:

Train a U-Net model:

    python training.py -input <spice_folder> <voltage_folder> -output <output_folder>

Example:

    python training.py -input training_data/spice training_data/voltage -output model_output

(Note: A pre-trained model `model_local_l.pth` is already included for quick inference.)


3. Inference:

Run inference on a new SPICE netlist:

    python inference.py -spice_file <spice_file> -ml_model <trained_model_path> -output <prediction_output_folder>

Example:

    python inference.py -spice_file benchmark/testcase1.sp -ml_model trained_model.pth -output prediction_results

-------------------------------------------
🔹 NOTES
-------------------------------------------
- All input maps are resized to 128x128 for consistency.
- Training uses Mean Squared Error (MSE) loss.
- Inference outputs IR drop predictions as .csv files.

===========================================

