from torchvision import datasets, transforms
from models.model import load_model
from metrics.sensitivity import sensitivity_score
import matplotlib.pyplot as plt


def main():
    model = load_model()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)
    image, label = dataset[0]
    image = image.unsqueeze(0)

    prediction = model(image).argmax(dim=1).item()
    scores = sensitivity_score(model, image)

    print("Actual:", label)
    print("Predicted:", prediction)
    print("Sensitivity scores:", scores)

    methods = ["black", "mean", "noise"]
    indices = [0, 1, 2, 3, 4]

    fig, axes = plt.subplots(len(indices), 4, figsize=(10, 12))

    for row, index in enumerate(indices):
        image, label = dataset[index]
        image = image.unsqueeze(0)
        prediction = model(image).argmax(dim=1).item()

        axes[row, 0].imshow(image.squeeze(), cmap="gray")
        axes[row, 0].set_title(f"Actual: {label}, Pred: {prediction}")

        for i, method in enumerate(methods):
            scores = sensitivity_score(model, image, method)
            axes[row, i + 1].imshow(scores.reshape(7, 7), cmap="hot", vmin=0, vmax=1)
            axes[row, i + 1].set_title(method.capitalize())

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("sensitivity_comparison.png", dpi=300)
    plt.show()



if __name__ == "__main__":
    main()