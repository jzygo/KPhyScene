"""Headless NVIDIA Vulkan setup, without changing the host driver installation."""

from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import subprocess
import uuid


# Euler XYZ degrees, measured in the pipeline's Z-up world. Both backends use
# the same studio directions; intensities are exposed separately from the dome.
STUDIO_LIGHTS = (
    ("Key", (25.0, -30.0, -25.0), "key_light_intensity", 1.0),
    ("Fill", (-35.0, 20.0, 130.0), "fill_light_intensity", 0.25),
)


def isaac_environment(environ=None) -> dict[str, str]:
    env = dict(os.environ if environ is None else environ)
    for name in list(env):
        if name.startswith("CONDA_") or name in {
            "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "LD_LIBRARY_PATH", "PYTHONHOME",
            "PYTHONEXE", "LD_PRELOAD",
        }:
            env.pop(name, None)
    # NVIDIA supports EGL as a Vulkan ICD for headless systems. The host's
    # GLX ICD can fail before vkCreateInstance even when CUDA works. Select
    # exactly one ICD to avoid duplicate devices; honour explicit overrides.
    if not env.get("VK_DRIVER_FILES") and not env.get("VK_ICD_FILENAMES"):
        env["VK_ICD_FILENAMES"] = str(Path(__file__).with_name("nvidia_egl_icd.json"))
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    return env


def _vulkan_device_uuids() -> list[str]:
    """Enumerate the same Vulkan device order that Kit uses (Vulkan 1.1)."""
    class ApplicationInfo(ct.Structure):
        _fields_ = [
            ("sType", ct.c_uint32), ("pNext", ct.c_void_p),
            ("name", ct.c_char_p), ("version", ct.c_uint32),
            ("engine", ct.c_char_p), ("engineVersion", ct.c_uint32),
            ("apiVersion", ct.c_uint32),
        ]

    class InstanceInfo(ct.Structure):
        _fields_ = [
            ("sType", ct.c_uint32), ("pNext", ct.c_void_p),
            ("flags", ct.c_uint32), ("application", ct.POINTER(ApplicationInfo)),
            ("layerCount", ct.c_uint32), ("layers", ct.c_void_p),
            ("extensionCount", ct.c_uint32), ("extensions", ct.c_void_p),
        ]

    class DeviceID(ct.Structure):
        _fields_ = [
            ("sType", ct.c_uint32), ("pNext", ct.c_void_p),
            ("deviceUUID", ct.c_ubyte * 16), ("driverUUID", ct.c_ubyte * 16),
            ("deviceLUID", ct.c_ubyte * 8), ("deviceNodeMask", ct.c_uint32),
            ("deviceLUIDValid", ct.c_uint32),
        ]

    class Properties(ct.Structure):
        _fields_ = [
            ("sType", ct.c_uint32), ("pNext", ct.c_void_p),
            # Oversized, aligned storage for the unused VkPhysicalDeviceProperties.
            ("properties", ct.c_uint64 * 128),
        ]

    vk = ct.CDLL("libvulkan.so.1")
    vk.vkCreateInstance.argtypes = [ct.POINTER(InstanceInfo), ct.c_void_p, ct.POINTER(ct.c_void_p)]
    vk.vkCreateInstance.restype = ct.c_int32
    vk.vkEnumeratePhysicalDevices.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_void_p)]
    vk.vkEnumeratePhysicalDevices.restype = ct.c_int32
    vk.vkGetPhysicalDeviceProperties2.argtypes = [ct.c_void_p, ct.POINTER(Properties)]
    vk.vkGetPhysicalDeviceProperties2.restype = None
    vk.vkDestroyInstance.argtypes = [ct.c_void_p, ct.c_void_p]
    vk.vkDestroyInstance.restype = None
    application = ApplicationInfo(sType=0, name=b"pipeline", apiVersion=(1 << 22) | (1 << 12))
    info = InstanceInfo(sType=1, application=ct.pointer(application))
    instance = ct.c_void_p()
    result = vk.vkCreateInstance(ct.byref(info), None, ct.byref(instance))
    if result != 0:
        raise RuntimeError(f"Vulkan preflight failed: vkCreateInstance returned {result}")
    try:
        count = ct.c_uint32()
        result = vk.vkEnumeratePhysicalDevices(instance, ct.byref(count), None)
        if result != 0 or count.value == 0:
            raise RuntimeError(f"Vulkan preflight failed: no devices (result={result})")
        devices = (ct.c_void_p * count.value)()
        result = vk.vkEnumeratePhysicalDevices(instance, ct.byref(count), devices)
        if result != 0:
            raise RuntimeError(f"Vulkan preflight failed: device enumeration returned {result}")
        identifiers = []
        for device in devices[:count.value]:
            identity = DeviceID(sType=1000071004)
            properties = Properties(sType=1000059001, pNext=ct.addressof(identity))
            vk.vkGetPhysicalDeviceProperties2(device, ct.byref(properties))
            identifiers.append(str(uuid.UUID(bytes=bytes(identity.deviceUUID))))
        return identifiers
    finally:
        vk.vkDestroyInstance(instance, None)


def gpu_ordinals(physical_gpu: int) -> tuple[int, int]:
    """Match nvidia-smi's physical GPU to Vulkan by UUID, never by index math."""
    physical = int(physical_gpu)
    if physical < 0:
        raise ValueError("physical GPU ordinal must be non-negative")
    requested = subprocess.check_output(
        ["nvidia-smi", "-i", str(physical), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True, timeout=15,
    ).strip().removeprefix("GPU-").lower()
    try:
        devices = _vulkan_device_uuids()
    except (OSError, AttributeError) as error:
        raise RuntimeError(f"Vulkan preflight failed: {error}") from error
    matches = [index for index, value in enumerate(devices) if value == requested]
    if len(matches) != 1:
        raise RuntimeError(
            f"Vulkan preflight failed: physical GPU {physical} ({requested}) has "
            f"{len(matches)} Vulkan matches; check the selected NVIDIA ICD"
        )
    return matches[0], physical
