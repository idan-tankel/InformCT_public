# NOTICE: Legacy Scripts with Internal Paths

## ⚠️ Important Information

The shell scripts in this directory (not in `templates/`) contain **internal filesystem paths** that were used during development. These scripts are retained as:

1. **Examples** - To show the structure of batch processing workflows
2. **Reference** - For users who may have similar internal setups
3. **Documentation** - To understand the original development environment

## These Scripts Will NOT Work Directly

The following scripts contain hardcoded paths to internal systems:
- `run_all_train.sh` - Uses `/shared-data6/inna/Liver/Liver_Data`
- `run_all_internal_train.sh` - Uses `/shared-data6/idan/exps/pet_ct/`
- `run_baseline_internal.sh` - Uses internal dataset paths
- `run_segmentation_lids.sh` - Uses `/shared-data6/` paths

**These paths do not expose sensitive data** - they are filesystem locations on development servers.

## What to Do Instead

### For End Users
Use the **template scripts** in the `templates/` directory:
```bash
cp templates/example_merlin_baseline.sh my_custom_script.sh
# Edit my_custom_script.sh with your own paths
```

See [scripts/README.md](README.md) for detailed instructions.

### For Developers
If you have a similar internal setup, you can:
1. Review the old scripts to understand the workflow
2. Create your own version with your paths
3. Add it to `.gitignore` so it's not committed:
   ```bash
   echo "scripts/my_internal_*.sh" >> .gitignore
   ```

## Why Keep These Files?

These legacy scripts demonstrate:
- Batch processing patterns
- Integration with file lists
- Error handling approaches
- Parameter passing conventions

They serve as **documentation of the development process** rather than executable code for public use.

## Security Note

These scripts have been reviewed and contain:
- ✅ No API keys or secrets
- ✅ No passwords or tokens
- ✅ No Protected Health Information (PHI)
- ⚠️ Internal filesystem paths (non-sensitive)

If you find any security concerns, please open an issue immediately.

## Alternative: Remove These Files

If you prefer a cleaner repository, these legacy scripts can be safely removed without affecting functionality:
```bash
rm scripts/*.sh  # Keep templates/
```

All necessary functionality is available through the Python tools in `tools/` and the template scripts in `templates/`.
