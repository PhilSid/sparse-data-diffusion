import argparse
import numpy as np
import torch
from scipy.stats import wasserstein_distance
import os
import json


def get_calo_images(directory, num_samples):
    directory = os.fsencode(directory)
    images = []
    for file in os.listdir(directory):
        filename = os.fsdecode(file)
        if filename.endswith(".npy"):
            image = np.load(os.path.join(
                directory, file))
            images.append(image)
    image_array = np.concat(images, axis=0)
    if num_samples != None:
        return image_array[:num_samples]
    return image_array


def calcEtaPhi(num_pixels, widthEta, widthPhi):
    etaEdges = np.linspace(-(num_pixels/2.)*widthEta,
                           (num_pixels/2.)*widthEta, num_pixels+1)
    etagrid = 0.5 * (etaEdges[:-1] + etaEdges[1:])

    phiEdges = np.linspace(-(num_pixels/2.)*widthPhi,
                           (num_pixels/2.)*widthPhi, num_pixels+1)
    phigrid = 0.5 * (phiEdges[:-1] + phiEdges[1:])

    eta = np.tile(etagrid, (num_pixels, 1))
    phi = np.tile(phigrid[::-1].reshape(-1, 1), (1, num_pixels))

    return eta, phi


def discrete_mass_muon(jet_image):
    '''
    Calculates the jet mass from a pixelated jet image
    Args:
    -----
        jet_image: numpy ndarray of dim (1, num_pixels, num_pixels)
    Returns:
    --------
        M: float, jet mass
    '''
    if len(jet_image.shape) == 2:
        image = jet_image[np.newaxis, :]
    else:
        image = jet_image
    eta, phi = calcEtaPhi(32, 0.025, 0.025)
    Px = np.sum(image * np.cos(phi), axis=(1, 2))
    Py = np.sum(image * np.sin(phi), axis=(1, 2))
    Pz = np.sum(image * np.sinh(eta), axis=(1, 2))
    E = np.sum(image * np.cosh(eta), axis=(1, 2))
    PT2 = np.square(Px) + np.square(Py)
    M2 = np.square(E) - (PT2 + np.square(Pz))
    M2 = M2.clip(min=0)
    M = np.sqrt(M2)
    return M


def discrete_pt_muon(jet_image):
    '''
    Calculates the jet transverse momentum from a pixelated jet image
    Args:
    -----
        jet_image: numpy ndarray of dim (1, num_pixels, num_pixels)
    Returns:
    --------
        float, jet transverse momentum
    '''
    if len(jet_image.shape) == 2:
        image = jet_image[np.newaxis, :]
    else:
        image = jet_image
    eta, phi = calcEtaPhi(32, 0.025, 0.025)
    Px = np.sum(image * np.cos(phi), axis=(1, 2))
    Py = np.sum(image * np.sin(phi), axis=(1, 2))
    return np.sqrt(np.square(Px) + np.square(Py))


def get_mass_pt_muon(samples):
    mass_values = []
    pt_values = []
    for i in range(samples.shape[0]):
        mass_values.append(float(discrete_mass_muon(samples[i])))
        pt_values.append(float(discrete_pt_muon(samples[i])))
    return mass_values, pt_values


def get_distance_MUON(image, samples, pixel_norm, pt_mass_norm):
    if pixel_norm == "gs":
        image = global_standard_norm(image)
    elif pixel_norm == "gmm":
        image = global_min_max_norm(image)
    elif pixel_norm == "ss":
        image = sample_standard_norm(image)
    elif pixel_norm == "smm":
        image = sample_min_max_norm(image)
    elif pixel_norm == "sto":
        image = sum_to_one_normalization(image)
    m0, p0 = get_mass_pt_muon(image)
    m1, p1 = get_mass_pt_muon(samples)

    m0, p0 = np.array(m0), np.array(p0)
    m1, p1 = np.array(m1), np.array(p1)
    if pt_mass_norm == "s":
        m0, p0 = global_standard_norm(m0), global_standard_norm(p0)
        m1, p1 = global_standard_norm(m1), global_standard_norm(p1)
    elif pt_mass_norm == "mm":
        m0, p0 = global_min_max_norm(m0), global_min_max_norm(p0)
        m1, p1 = global_min_max_norm(m1), global_min_max_norm(p1)

    pt_dist = wasserstein_distance(p0, p1)
    mass_dist = wasserstein_distance(m0, m1)
    return (pt_dist, mass_dist)


def global_standard_norm(x):
    x_mean, x_std = x.mean(), x.std(ddof=0)
    return (x-x_mean) / (x_std+1e-10)


def global_min_max_norm(x):
    return (x-x.min())/(x.max()-x.min())


def sum_to_one_normalization(x):
    sums = x.sum(axis=(1, 2), keepdims=True)
    return x / (sums + 1e-10)


def sample_standard_norm(x):
    flattened = x.reshape(x.shape[0], -1)

    means = flattened.mean(axis=1, keepdims=True)
    stds = flattened.std(axis=1, keepdims=True)

    normalized = (flattened-means)/(stds+1e-10)

    return normalized.reshape(x.shape)


def sample_min_max_norm(x):
    flattened = x.reshape(x.shape[0], -1)

    mins = flattened.min(axis=1, keepdims=True)
    maxs = flattened.max(axis=1, keepdims=True)

    minmax = (flattened - mins) / (maxs-mins+1e-10)

    return minmax.reshape(x.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Analyze Sparsity')
    parser.add_argument('--dataset_path', type=str,
                        default=None, help='Path to images')
    parser.add_argument('--generated_path', type=str,
                        default=None, help='Path to images')
    parser.add_argument('--num_samples', type=int,
                        default=None, help='Number of samples')
    parser.add_argument('--pt_mass_norm', type=str,
                        choices=["s", "mm", "no"], nargs='+', help='Normalization of pt_mass', default=["no"])
    parser.add_argument('--pixel_norm', type=str,
                        choices=["ss", "smm", "gs", "gmm", "sto", "no"], nargs='+', help='Normalization of pixels', default=["gs"])
    args = parser.parse_args()

    real_images = np.load(args.dataset_path)
    generated_images = get_calo_images(args.generated_path, args.num_samples)
    assert isinstance(generated_images, np.ndarray)

    metrics = {"Real sparsity": 1 -
               (np.count_nonzero(real_images)/real_images.size),
               "Generated sparsity": 1 -
               (np.count_nonzero(generated_images)/generated_images.size)}
    for pixel_norm in args.pixel_norm:
        for pt_mass_norm in args.pt_mass_norm:
            (pt, mass) = get_distance_MUON(real_images,
                                           generated_images, pixel_norm, pt_mass_norm)
            metrics["Pt"] = pt.item()
            metrics["Mass"] = mass.item()
            print(
                f"Pixel norm {pixel_norm} pt_mass_norm {pt_mass_norm} {metrics}")
            filename = "metrics"
            filename = filename + "_" + pixel_norm
            filename = filename + "_" + pt_mass_norm + ".json"
            with open(os.path.join(args.generated_path, filename), "w") as outfile:
                json.dump(metrics, outfile)
