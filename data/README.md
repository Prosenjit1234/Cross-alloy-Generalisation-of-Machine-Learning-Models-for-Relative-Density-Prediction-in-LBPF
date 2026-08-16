# Dataset

This directory is where `dataset.xlsx` goes. The file is not redistributed here;
download it from the original source:

  Harvard Dataverse, doi:10.7910/DVN/VPBQK8

Data descriptor:

  G. O. Barrionuevo, I. La Fe-Perdomo and J. A. Ramos-Grez, "Laser powder bed
  fusion dataset for relative density prediction of commercial metallic
  alloys," Scientific Data 12, 375 (2025).
  doi:10.1038/s41597-025-04576-x

The scripts read the sheet named `data`, which should contain 1,579 rows with
columns for material, laser power, scan speed, hatch space, layer thickness,
spot size, geometric factor, D50, density measurement method, atmosphere,
printed geometry, printer model, DOI and relative density.

Quick check after downloading:

```python
import pandas as pd
d = pd.read_excel('data/dataset.xlsx', 'data')
assert len(d) == 1579 and d.Material.nunique() == 6 and d.DOI.nunique() == 86
```
