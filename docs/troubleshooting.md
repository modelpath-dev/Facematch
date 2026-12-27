# Troubleshooting

This guide covers common setup and runtime problems in Facematch. Start with the checks in the first section, then use the section that matches the symptom.

## Before you start

1. Confirm that Python 3.10 or newer is installed with `python --version`.
2. Install the project dependencies from the repository root with `pip install -r requirements.txt`.
3. Run the app from the repository root with `python main.py` so relative paths resolve as expected.
4. Keep the full terminal output if the app exits. The last traceback lines usually name the missing module, file, or device.

## The app does not start

- If Python reports that a module is missing, reinstall the dependencies in the same Python environment that runs `main.py`.
- If Tkinter is missing, install the Tk support package for your Python distribution and try again.
- If the window opens and closes at once, run the app from a terminal instead of double clicking the file so the error stays visible.

## The webcam does not open

- Close other apps that may be using the camera, then restart Facematch.
- Check the operating system camera permission for Python or your terminal.
- Try another camera index if the machine has more than one camera.
- Test the camera in a built in camera app. If it fails there too, fix the device or driver first.

## Faces are not detected

- Use even, front facing light and avoid a bright window behind the subject.
- Move closer to the camera and keep the whole face inside the frame.
- Remove hats, masks, or other items that cover key facial features while testing.
- Confirm that the Haar cascade files expected by the project are present and readable.

## Recognition is inaccurate

- Capture training images in the same lighting and camera position used for recognition.
- Add varied training samples for each person, including small changes in angle and expression.
- Retrain after adding or removing people so the saved model matches the current dataset.
- Use clear, unique names for each person to avoid label confusion.

## Model or dataset files are missing

- Check that the dataset and model directories named in the README exist.
- Do not rename generated model files by hand unless you also update the code or configuration that loads them.
- If a model file is corrupt or from an older dataset, move it aside, retrain, and test again.

## Reporting a problem

Open an issue with your operating system, Python version, the command you ran, the full error message, and the steps that reproduce the problem. Do not attach private face images or trained models that contain personal data.
