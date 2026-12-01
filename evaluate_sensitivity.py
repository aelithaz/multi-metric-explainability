import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from models.model import load_model
from metrics.sensitivity import sensitivity_score
import matplotlib.pyplot as plt
from pathlib import Path
import time


def confidence_drop(model, image, regions, perturbation="flip"):
    with torch.no_grad():
        original = model(image).softmax(dim=1)
        predicted = original.argmax(dim=1).item()
        confidence = original[0, predicted].item()

        modified = image.clone()

        for index in regions:
            row = (int(index) // 7) * 4
            col = (int(index) % 7) * 4
            region = modified[:, :, row:row + 4, col:col + 4]

            if perturbation == "flip":
                region[:] = region.flip(dims=[-1, -2])
            elif perturbation == "invert":
                region[:] = (1 - 2 * 0.1307) / 0.3081 - region
            elif perturbation == "blur":
                region[:] = F.avg_pool2d(
                    region, kernel_size=3, stride=1,
                    padding=1, count_include_pad=False
                )
            else:
                raise ValueError("Unknown perturbation")

        output = model(modified).softmax(dim=1)
        return confidence - output[0, predicted].item()


def main():
    torch.manual_seed(42)
    model = load_model()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)

    methods = ["black", "mean", "noise", "random"]
    perturbations = ["flip", "invert", "blur"]
    k_values = [1, 3, 5, 10, 15]

    results = {
        perturbation: {
            method: {k: [] for k in k_values}
            for method in methods
        }
        for perturbation in perturbations
    }

    runtimes = {method: [] for method in methods}

    num_images = 100

    for index in range(num_images):
        image, label = dataset[index]
        image = image.unsqueeze(0)

        for method in methods:
            start = time.perf_counter()

            if method == "random":
                regions = torch.randperm(49)
            else:
                scores = sensitivity_score(model, image, method)
                regions = scores.topk(max(k_values)).indices

            runtimes[method].append(time.perf_counter() - start)

            for perturbation in perturbations:
                for k in k_values:
                    drop = confidence_drop(
                        model, image, regions[:k], perturbation
                    )
                    results[perturbation][method][k].append(drop)

        if (index + 1) % 10 == 0:
            print(f"Processed {index + 1}/{num_images} images")

    Path("results").mkdir(exist_ok=True)

    for perturbation in perturbations:
        plt.figure()
        print(f"\nEvaluation Perturbation: {perturbation.capitalize()}")

        for method in methods:
            averages = [
                sum(results[perturbation][method][k]) / num_images * 100
                for k in k_values
            ]

            print(f"\n{method.capitalize()}:")
            for k, average in zip(k_values, averages):
                print(f"K={k}: {average:.2f} percentage points")

            plt.plot(k_values, averages, marker="o", label=method.capitalize())

        plt.xlabel("Number of Perturbed Regions (K)")
        plt.ylabel("Average Confidence Drop (Percentage Points)")
        plt.title(f"Sensitivity vs. Random - {perturbation.capitalize()}")
        plt.xticks(k_values)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        filename = "sensitivity_topk" if perturbation == "flip" else f"sensitivity_{perturbation}"
        plt.savefig(f"results/{filename}.png", dpi=300)

    plt.figure()

    average_runtimes = [
        sum(runtimes[method]) / num_images * 1000
        for method in methods
    ]

    print("\nAverage Runtime:")
    for method, runtime in zip(methods, average_runtimes):
        print(f"{method.capitalize()}: {runtime:.3f} ms")

    plt.bar(methods, average_runtimes)
    plt.ylabel("Average Runtime (ms)")
    plt.title(f"Sensitivity Runtime ({num_images} Images)")
    plt.tight_layout()
    plt.savefig("results/sensitivity_runtime.png", dpi=300)

    plt.show()


if __name__ == "__main__":
    main()
