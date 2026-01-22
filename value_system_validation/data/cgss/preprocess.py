import pandas as pd
import numpy as np
import os

# load first 10 rows of data.csv
# first read the header to obtain column names
temp = pd.read_csv('./cgss_data.csv', nrows=1)
# define converters: try to convert to int, otherwise keep as str
converters = {
    col: (lambda x: int(x) if x.lstrip('-').isdigit() else x)
    for col in temp.columns
}
data = pd.read_csv('./cgss_data.csv', nrows=10, converters=converters)

# save the first 10 rows to a new file
data.to_csv('./cgss_data_small.csv', index=False)
