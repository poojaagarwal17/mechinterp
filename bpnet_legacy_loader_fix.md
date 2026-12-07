# BPNet-OSKN loader fix for Python 3.9 / TensorFlow 2.10

Replace the existing `load_bpnet_model` function in `bpnet.ipynb` with this entire cell:

```python
def load_bpnet_model(args: argparse.Namespace) -> keras.Model:
    if args.loader:
        loader = import_callable(args.loader)
        model = loader(checkpoint=args.checkpoint)

    elif args.model:
        try:
            # Normal path for current Keras checkpoints.
            model = keras.models.load_model(
                args.model,
                custom_objects={"tf": tf},
                compile=False,
            )

        except ValueError as exc:
            if "bad marshal data" not in str(exc):
                raise

            # BPNet-OSKN was saved by Python 3.7 / Keras 2.2.4. Its eight
            # final Lambda layers are weightless identity wrappers used only
            # to name outputs. Replace those wrappers with equivalent linear
            # Activation layers, then load the original trained weights.
            import h5py

            with h5py.File(args.model, "r") as handle:
                model_config = handle.attrs["model_config"]

            if isinstance(model_config, bytes):
                model_config = model_config.decode("utf-8")

            config = json.loads(model_config)

            expected_outputs = {
                f"{factor}/{head}"
                for factor in ("Oct4", "Sox2", "Nanog", "Klf4")
                for head in ("profile", "counts")
            }

            replaced = []
            for layer in config["config"]["layers"]:
                if layer["class_name"] != "Lambda":
                    continue

                name = layer["config"]["name"]
                if name not in expected_outputs:
                    raise ValueError(
                        f"Unexpected legacy Lambda layer {name!r}; "
                        "cannot safely replace it."
                    )

                layer["class_name"] = "Activation"
                layer["config"] = {
                    "name": name,
                    "trainable": True,
                    "dtype": "float32",
                    "activation": "linear",
                }
                replaced.append(name)

            if set(replaced) != expected_outputs:
                raise ValueError(
                    "Did not find the expected eight BPNet-OSKN output "
                    f"Lambda layers. Found: {replaced}"
                )

            model = keras.models.model_from_json(json.dumps(config))
            model.load_weights(args.model, by_name=True)

            print(
                "Loaded legacy BPNet-OSKN by replacing its eight "
                "output identity Lambda layers."
            )

    else:
        raise ValueError(
            "Provide either --model or --loader plus --checkpoint."
        )

    if not isinstance(model, keras.Model):
        raise TypeError(
            f"Loader returned {type(model)}, not tf.keras.Model."
        )

    return model
```

Keep the calling cell as follows:

```python
class NotebookArgs:
    model = MODEL_PATH
    loader = LOADER_SPEC
    checkpoint = CHECKPOINT_PATH


args = NotebookArgs()
model = load_bpnet_model(args)

print("Model:", model.name)
print("Inputs:", [(x.name, tuple(x.shape), x.dtype) for x in model.inputs])
print("Outputs:", list(zip(model.output_names, model.outputs)))
```

The configuration should be:

```python
MODEL_PATH = "/scratch/users/poojaa/interpretability/bpnet.model.h5"
LOADER_SPEC = None
CHECKPOINT_PATH = None
```

Run the cells in this order:

1. The main imports/functions cell containing the replacement loader.
2. The configuration cell defining `MODEL_PATH`.
3. The `NotebookArgs` and model-loading cell.

If `h5py` is reported missing, ensure the notebook is using the same TensorFlow 2.10 module/kernel shown earlier in the notebook.
