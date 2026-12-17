# World Happiness Report Streamlit App

## 1. Project Overview

This interactive Streamlit application explores the 2019 World Happiness Report. Users can compare countries based on happiness, GDP per capita, social support, life expectancy, and freedom to make life choices. The app updates summary metrics and a filtered data table whenever users change the sidebar filters.

This project demonstrates my foundational Python, pandas, data exploration, and interactive app development skills.

**Data source:** [Included 2019 happiness CSV](data/your_data.csv); see the [World Happiness Report 2019](https://worldhappiness.report/ed/2019/) for the report and its context.

## 2. Live App

**Streamlit App:** [Launch the World Happiness Report Explorer](https://tran-data-science-portfolio-wab9mvpqdfjerykfdtsdsj.streamlit.app)

## 3. How to Run Locally

1. Clone or download [my portfolio repository](https://github.com/dontrann/Tran-Data-Science-Portfolio).
2. Open the main repository folder in VS Code and open its terminal.
3. Install the dependencies:

   ```bash
   python -m pip install -r basic_streamlit_app/requirements.txt
   ```

4. Start the app:

   ```bash
   python -m streamlit run basic_streamlit_app/main.py
   ```

5. Open http://localhost:8501 and explore the sidebar filters.

## 4. Required Libraries

The project's [requirements.txt](requirements.txt) lists:

- Streamlit
- pandas

## 5. Methods and Interactive Settings

| Setting | Purpose |
|---|---|
| Happiness score | Filter countries within a selected happiness-score range |
| GDP per capita | Filter countries within a selected GDP range |
| Country selection | Focus on selected countries |
| Additional filter | Narrow the results by social support, healthy life expectancy, or freedom |

The app uses pandas filtering and descriptive statistics. The number of countries and average happiness score are updated based on the filtered results.

## 6. References

- [World Happiness Report 2019](https://worldhappiness.report/ed/2019/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [pandas Documentation](https://pandas.pydata.org/docs/)
