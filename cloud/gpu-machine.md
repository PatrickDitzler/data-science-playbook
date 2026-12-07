# Example: one cloud machine with a GPU

**What it does.**
Rents one Linux machine with a GPU, sets it up, runs a template on the GPU, and copies the results back to your laptop.

**What to change.**
`<repository-url>` (from the **Code** button on GitHub), `user@machine` (your provider shows it after the machine starts), the template and file names, and the data path.

1. Start a Linux machine with a GPU in your provider's website, and note its address.
   Pick an NVIDIA GPU: the setup installs GPU builds for it.
2. On your laptop, connect to it:

   ```bash
   ssh user@machine
   ```

3. On the machine, get the code and set it up with GPU builds:

   ```bash
   git clone <repository-url> data-science-playbook
   cd data-science-playbook
   bash setup.sh --gpu
   ```

   The check at the end says whether it found the GPU and what `auto` will pick.
   If the setup installed uv, type `exit`, then `ssh user@machine` again, so the shell finds uv.

4. Still on the machine, run the template on the GPU:

   ```bash
   uv run dskit new 10-model-finetuning/finetune_text_classifier my-project
   DSKIT_DEVICE=gpu uv run dskit run projects/my-project/finetune_text_classifier.py
   ```

5. Back on your laptop, copy the results down:

   ```bash
   scp -r user@machine:data-science-playbook/projects/my-project ./my-project-results
   scp -r user@machine:data-science-playbook/data/outputs ./outputs-from-cloud
   ```

6. **Switch the machine off or delete it** in the provider's website.
   It costs money for every hour it is on, even when idle.

To use your own data, copy it up first (for example `scp mydata.csv user@machine:data-science-playbook/data/`), or set `DSKIT_DATA_DIR` to a disk the provider attached.

Last checked: December 2026.
