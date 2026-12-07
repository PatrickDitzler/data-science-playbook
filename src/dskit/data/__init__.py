"""Find and load every dataset the playbook uses, or stand-in data in its place."""

from dskit.data.loaders import load_dataset, load_table

__all__ = ["load_dataset", "load_table"]
