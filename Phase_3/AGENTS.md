1. During model training, all hyperparameters shall be stored in external files such as JSON and read in Python.

2. Two model training modes shall be designed: **test mode** and **real training mode**.
Test mode is only used to verify whether the code and model can run properly on the dataset, so parameters such as a small number of epochs should be set.
Hyperparameters for both test mode and real training mode shall be stored in the same JSON file.
The Python script shall provide a `test` interface that can be passed as a command-line argument, with a default value of `false` (real training). If set to `true`, test training will be used.
Note that the two modes only differ in the selected training hyperparameters; the model structure and other components must remain unchanged.

3. Prompt messages shall be printed in the code before and after model training to facilitate monitoring the training progress and subsequent debugging.

4. Do not execute the actual training process or any long-running scripts. Instead, consult the human user and let the human run them manually in the terminal.

5. Before coding, you should also remember `./Phase_2/doc/report.md`, especially "Notes for next phase"