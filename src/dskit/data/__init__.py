"""Find, load and fake every dataset the playbook uses."""

from dskit.data.loaders import load_dataset, load_table

__all__ = ["load_dataset", "load_table"]
