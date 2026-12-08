"""Train three GeoFedGNN models on the small spatial graph bundled with the package."""


def main():
    try:
        from geofedgnn import HGeoFedGNN, HVGeoFedGNN, VGeoFedGNN, load_dataset
    except ModuleNotFoundError as exc:
        if exc.name != "geofedgnn":
            raise
        raise SystemExit(
            "This example requires the GeoFedGNN training package. See the access "
            "section of this repository's README. If you have the training source "
            "checkout containing pyproject.toml, run 'python -m pip install -e .' "
            "there. To explore ownership in the public checkout, run "
            "'python examples/ownership_demo.py'."
        ) from None
    import torch

    # One CPU thread is enough for this 8-by-8 grid.
    torch.set_num_threads(1)
    graph, ownership = load_dataset()
    jurisdictions, agencies = ownership.availability.shape
    print(f"{graph.num_nodes} areas, {jurisdictions} jurisdictions, {agencies} agencies")
    print(f"{int(graph.train_mask.sum())} training areas, "
          f"{int(graph.val_mask.sum())} validation areas, {int(graph.test_mask.sum())} test areas")

    settings = dict(rounds=20, hidden_dim=8, embedding_dim=4, seed=27, device="cpu")
    models = [
        # Agencies observe different features for the same areas.
        ("Vertical", VGeoFedGNN(fusion="concat", **settings)),
        # Each jurisdiction trains on its own areas and internal edges.
        ("Horizontal", HGeoFedGNN(profile="summary", n_clusters=2, local_epochs=2, **settings)),
        # Jurisdictions share matching agency encoders and keep local prediction heads.
        ("Hybrid", HVGeoFedGNN(head_scope="local", n_clusters=2, v_rounds=2, **settings)),
    ]

    # Pick one held-out area so we can compare all three predictions to its target.
    test_area = int(torch.where(graph.test_mask)[0][0])
    print(f"Test area {test_area} has observed target {float(graph.y[test_area]):.3f}")
    for name, model in models:
        model.fit(graph, ownership)
        predictions = model.predict()  # One prediction per area, in graph order.
        scores = model.metrics(split="test")
        print(f"{name:10} predicted {float(predictions[test_area]):.3f}   "
              f"test R² {scores['r2']:.3f}   RMSE {scores['rmse']:.3f}")


if __name__ == "__main__":
    main()
