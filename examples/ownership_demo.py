"""Print the data visible to each jurisdiction in a four-area spatial graph."""


def main():
    jurisdictions = {"North": ("A", "B"), "South": ("C", "D")}
    edges = [("A", "B"), ("B", "C"), ("C", "D")]
    available = {"North": ("census", "environment"), "South": ("census",)}

    # Synthetic values indexed by feature owner, then by area.
    features = {
        "census": {"A": 12, "B": 18, "C": 9, "D": 15},
        "environment": {"A": 3, "B": 5},
    }

    for jurisdiction, areas in jurisdictions.items():
        local_edges = [(u, v) for u, v in edges if u in areas and v in areas]
        print(f"{jurisdiction}: areas {', '.join(areas)}, internal edges {local_edges}")
        for owner in available[jurisdiction]:
            values = {area: features[owner][area] for area in areas}
            print(f"  {owner}: {values}")


if __name__ == "__main__":
    main()
