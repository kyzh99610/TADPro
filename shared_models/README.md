# Shared tracking models

No trained model comes with TADPro. Train one on your own videos (the app's Help, steps 1 and 2, or
`docs/LABELING_GUIDE.md`), or put a model file from another computer here (`<name>.model.zip`, made with
`tadpole model export <name>`) and run `Set up this computer.bat`: it installs every file here that is not
installed yet. On the command line:

    uv run --project tadpole_behavior tadpole model import shared_models\my_model.model.zip

Each test can have its own model: `tracking\runs\recommended_model.txt` says which one is used for which test, e.g.

    my_model_lvd
    light_dark: my_model_lvd
    green_light: my_model_gvl

`tadpole model list` shows the models installed and what each is used for. If a test's model is missing, the default
model (the first line of that file) is used instead.
