# Tidy Data Project: 2008 Olympic Medalists

## 1. Project Overview

This Jupyter Notebook cleans and transforms a wide dataset of 2008 Summer Olympics medalist records into tidy data. It uses Python and pandas to reshape the dataset, check data quality, summarize results, and create visualizations by gender, medal color, and sport.

This project demonstrates my ability to prepare messy data for meaningful analysis and communicate findings with clear charts.

**Data source:** [Olympic medalists CSV included in this project](olympics_08_medalists.csv). The original file has 1,875 rows and 71 columns; the cleaned dataset has 1,875 records and four columns: medalist_name, gender, sport, and medal.

## 2. Live App

This is a notebook-based analysis, not a Streamlit app. View the [Jupyter Notebook](TidyData_Olympics_2008_.ipynb) on GitHub.

## 3. How to Run Locally

1. Clone or download [my portfolio repository](https://github.com/dontrann/Tran-Data-Science-Portfolio).
2. Open the main repository folder in VS Code.
3. Install the libraries:

   ```bash
   python -m pip install pandas matplotlib seaborn jupyter
   ```

4. Open the TidyData-Project folder, keeping the CSV and notebook together:

   ```bash
   cd TidyData-Project
   jupyter notebook TidyData_Olympics_2008_.ipynb
   ```

5. Run all notebook cells in order.

## 4. Required Libraries

- pandas — data reshaping and analysis
- Matplotlib — graphs
- Seaborn — visualization
- Jupyter Notebook — running the analysis

## 5. Methods and Interactive Settings

- Use `pd.melt()` to transform columns for sport and gender into observations.
- Use `dropna()` to remove rows without a listed medal, and `str.split()` to separate gender and sport.
- Check the cleaned data for missing values, duplicates, and inconsistent categories.
- Create separate observational-unit tables and a pivot table counting medalist records.
- Create a grouped bar chart for medal colors by gender and a horizontal bar chart for sports with the most listed medalists.

The dataset includes 1,032 male and 843 female medalist records. These count individual listed athletes, including team-sport players, rather than Olympic medal events.

The notebook contains both visualizations and can be rerun using the bundled CSV.

## 6. References

- [Hadley Wickham: Tidy Data](https://vita.had.co.nz/papers/tidy-data.pdf)
- [pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)

