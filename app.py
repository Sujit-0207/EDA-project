import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from google import genai
from google.genai import types
import plotly.express as px
import os
from dotenv import load_dotenv

load_dotenv()

def upload_file():
    uploaded_file = st.file_uploader("Choose a .csv file", type=["csv"])
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    else:
        st.warning("Please upload a .csv file.")
        return None

def generate_profile(df):
    if df is not None:
        st.write("## Data Preview")
        st.write(df.head())
        
        st.write("## Basic Statistics")
        st.write(df.describe())
        
        st.write("## Missing Values")
        st.write(df.isnull().sum())
        
        st.write("## Data Types")
        st.write(df.dtypes)
        
        st.write("## Interactive Plots")
        numerical_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Display charts for all numerical features
        for column in numerical_columns:
            st.write(f"### Visualization for {column}")
            fig, ax = plt.subplots(figsize=(6, 4))  # smaller figure size
            sns.histplot(df[column], kde=True, ax=ax)
            st.pyplot(fig)
            
            fig, ax = plt.subplots(figsize=(6, 4))  # smaller figure size
            sns.boxplot(x=df[column], ax=ax)
            st.pyplot(fig)
    else:
        st.warning("No data available for profiling.")

def feature_engineering(df):
    numerical_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    st.write("Select a transformation:")
    transformation = st.selectbox("Transformation", ["Log Transform", "Normalization"])
    
    selected_column = st.selectbox("Select a column for transformation", numerical_columns)
    
    if st.button("Apply Transformation") and selected_column:
        transformed_df = df.copy()
        if transformation == "Log Transform":
            transformed_df[selected_column] = transformed_df[selected_column].apply(lambda x: np.log(x) if x > 0 else x)
        elif transformation == "Normalization":
            transformed_df[selected_column] = (transformed_df[selected_column] - transformed_df[selected_column].mean()) / transformed_df[selected_column].std()
        
        st.write("Transformed Data:")
        st.write(transformed_df)
        
        st.write("## Interactive Plots for Transformed Data")
        st.write(f"### Histogram for {selected_column}")
        fig, ax = plt.subplots(figsize=(6, 4))  # smaller figure size
        sns.histplot(transformed_df[selected_column], kde=True, ax=ax)
        st.pyplot(fig)
        
        st.write(f"### Boxplot for {selected_column}")
        fig, ax = plt.subplots(figsize=(6, 4))  # smaller figure size
        sns.boxplot(x=transformed_df[selected_column], ax=ax)
        st.pyplot(fig)

def dashboard_tab():
    st.header("County Health Rankings Dashboard")
    try:
        df = pd.read_csv("data/County_Health_Rankings.csv")
        
        # Data Cleaning
        if 'Raw value' in df.columns:
            df['Raw value'] = pd.to_numeric(df['Raw value'], errors='coerce')
        
        # Get numeric and categorical columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

        # Sidebar Filters
        st.sidebar.subheader("Dashboard Configuration")
        
        # Filter by State
        all_states = sorted(df['State'].dropna().astype(str).unique().tolist()) if 'State' in df.columns else []
        selected_states = st.sidebar.multiselect("Filter by State", all_states, default=all_states[:5] if all_states else [])
        
        # Filter DataFrame
        if selected_states and 'State' in df.columns:
            filtered_df = df[df['State'].isin(selected_states)]
        else:
            filtered_df = df

        # Dynamic Feature Selection
        st.sidebar.subheader("Visualization Settings")
        
        default_numeric = 'Raw value' if 'Raw value' in numeric_cols else (numeric_cols[0] if numeric_cols else None)
        default_cat = 'State' if 'State' in categorical_cols else (categorical_cols[0] if categorical_cols else None)
        
        selected_metric = st.sidebar.selectbox("Select Metric (Y-axis/Size)", numeric_cols, index=numeric_cols.index(default_numeric) if default_numeric in numeric_cols else 0)
        selected_category = st.sidebar.selectbox("Select Category (Group By)", categorical_cols, index=categorical_cols.index(default_cat) if default_cat in categorical_cols else 0)

        # --- Dashboard Layout ---
        
        # 1. Key Metrics
        st.subheader("Key Statistics")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Records", len(filtered_df))
        c2.metric(f"Mean {selected_metric}", f"{filtered_df[selected_metric].mean():.2f}")
        c3.metric(f"Median {selected_metric}", f"{filtered_df[selected_metric].median():.2f}")
        
        st.markdown("---")

        # 2. Main Visualizations
        col_main_1, col_main_2 = st.columns(2)
        
        with col_main_1:
            st.subheader(f"Average {selected_metric} by {selected_category}")
            if selected_metric and selected_category:
                avg_data = filtered_df.groupby(selected_category)[selected_metric].mean().reset_index()
                fig_bar = px.bar(
                    avg_data, 
                    x=selected_category, 
                    y=selected_metric, 
                    color=selected_metric, 
                    template="plotly_dark",
                    title=f"Avg {selected_metric} per {selected_category}"
                )
                st.plotly_chart(fig_bar, width=True)

        with col_main_2:
            st.subheader(f"Top 10 {selected_category} by {selected_metric}")
            if selected_metric and selected_category:
                 top_data = filtered_df.nlargest(10, selected_metric)
                 fig_top = px.bar(
                     top_data, 
                     x=selected_metric, 
                     y=selected_category, 
                     orientation='h', 
                     color=selected_category, 
                     title=f"Top 10 {selected_category}", 
                     template="plotly_dark"
                 )
                 st.plotly_chart(fig_top, width=True)

        # 3. Distribution & Scatter
        col_sec_1, col_sec_2 = st.columns(2)
        
        with col_sec_1:
             st.subheader(f"Distribution of {selected_metric}")
             fig_hist = px.histogram(
                 filtered_df, 
                 x=selected_metric, 
                 color=selected_category if len(filtered_df[selected_category].unique()) < 20 else None, # Only color if not too many categories
                 marginal="box", 
                 template="plotly_dark"
             )
             st.plotly_chart(fig_hist, width=True)
        
        with col_sec_2:
            st.subheader("Advanced Scatter Plot")
            x_axis = st.selectbox("Select X-axis", numeric_cols, index=0)
            y_axis = st.selectbox("Select Y-axis", numeric_cols, index=1 if len(numeric_cols) > 1 else 0)
            size_axis = st.selectbox("Select Bubble Size (Optional)", ["None"] + numeric_cols)
            
            # handle size param
            size_param = None
            if size_axis != "None":
                 # Clean size column to replace NaNs with 0 and ensure positive values for size
                 # Use .loc to avoid SettingWithCopyWarning if filtered_df is a slice
                 if isinstance(filtered_df, pd.DataFrame): # Ensure it's a dataframe
                      filtered_df = filtered_df.copy() # Make it a copy to be safe
                 filtered_df[size_axis] = filtered_df[size_axis].fillna(0).apply(lambda x: max(0, x))
                 size_param = size_axis

            fig_scatter = px.scatter(
                filtered_df, 
                x=x_axis, 
                y=y_axis, 
                color=selected_category, 
                size=size_param, 
                hover_data=filtered_df.columns[:5],
                template="plotly_dark",
                title=f"{y_axis} vs {x_axis}"
            )
            st.plotly_chart(fig_scatter, width=True)

        # 4. Correlation Matrix
        st.subheader("Correlation Matrix (Numeric Features)")
        # Allow user to multiselect columns for heatmap to avoid overcrowding
        selected_corr_cols = st.multiselect("Select Columns for Heatmap", numeric_cols, default=numeric_cols[:10] if numeric_cols else [])
        if selected_corr_cols:
            corr_df = filtered_df[selected_corr_cols].corr()
            fig_corr = px.imshow(
                corr_df, 
                text_auto=True, 
                aspect="auto", 
                color_continuous_scale='RdBu_r', 
                template="plotly_dark"
            )
            st.plotly_chart(fig_corr, width=True)

    except FileNotFoundError:
        st.error("Data file not found at 'data/County_Health_Rankings.csv'. Please check the path.")
    except Exception as e:
        st.error(f"An error occurred in Dashboard: {e}")

def chat_interface(df=None):
    st.subheader("AI Data Assistant")
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.warning("GEMINI_API_KEY not found in environment variables. Please add it to your .env file.")
        return

    try:
         client = genai.Client(api_key=api_key)
    except Exception as e:
         st.error(f"Failed to initialize Gemini Client: {e}")
         return

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask about your data..."):
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Prepare context
        context = ""
        if df is not None:
            # Provide a summary of the dataframe
            context = f"""
            You are analyzing a pandas DataFrame.
            Here is the first 5 rows:
            {df.head().to_markdown()}
            
            Columns: {list(df.columns)}
            Statistics:
            {df.describe().to_markdown()}
            """
        
        full_prompt = f"{context}\n\nUser Query: {prompt}"

        try:
            # Use the latest available model
            model_name = "gemini-2.5-flash"
            response = client.models.generate_content(
                model=model_name,
                contents=full_prompt
            )

            with st.chat_message("assistant"):
                st.markdown(response.text)
            st.session_state.messages.append({"role": "assistant", "content": response.text})
            
        except Exception as e:
             st.error(f"Error calling Gemini API: {e}. Available models include gemini-2.5-flash.")

def unified_data_tab():
    st.header("Unified Data Management")
    st.write("Merge multiple CSV files into a universal template.")
    
    data_dir = "data"
    if not os.path.exists(data_dir):
        st.error(f"Directory '{data_dir}' not found.")
        return

    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    if not csv_files:
        st.warning("No CSV files found in 'data/' directory.")
        return

    selected_files = st.multiselect("Select files to unify", csv_files, default=csv_files)
    
    if st.button("Load and Unify"):
        if selected_files:
            dfs = []
            progress_bar = st.progress(0)
            for i, file in enumerate(selected_files):
                file_path = os.path.join(data_dir, file)
                try:
                    df = pd.read_csv(file_path, low_memory=False)
                    df['Source_File'] = file
                    dfs.append(df)
                    progress_bar.progress((i + 1) / len(selected_files))
                except Exception as e:
                    st.error(f"Error reading {file}: {e}")
            
            if dfs:
                unified_df = pd.concat(dfs, ignore_index=True)
                st.session_state['unified_df'] = unified_df
                st.success(f"Successfully unified {len(dfs)} files. Loaded into memory.")
            else:
                st.warning("No valid dataframes to unify.")

    # Main Unified Data Interface
    if 'unified_df' in st.session_state:
        df = st.session_state['unified_df']
        
        st.markdown("---")
        st.subheader("Data Overview")
        st.write(f"**Total Rows:** {df.shape[0]} | **Total Columns:** {df.shape[1]}")
        st.dataframe(df.head())

        # --- Preprocessing Section ---
        with st.expander("🛠️ Preprocessing Tools", expanded=True):
            col1, col2, col3 = st.columns(3)
            with col1:
                clean_missing_num = st.checkbox("Fill Missing Numeric (Mean)", value=False)
            with col2:
                clean_missing_cat = st.checkbox("Fill Missing Categorical ('Unknown')", value=False)
            with col3:
                remove_duplicates = st.checkbox("Remove Duplicates", value=False)
            
            if st.button("Apply Preprocessing"):
                new_df = df.copy()
                if remove_duplicates:
                    initial_len = len(new_df)
                    new_df = new_df.drop_duplicates()
                    st.toast(f"Removed {initial_len - len(new_df)} duplicates.")
                
                if clean_missing_num:
                    num_cols = new_df.select_dtypes(include=[np.number]).columns
                    new_df[num_cols] = new_df[num_cols].fillna(new_df[num_cols].mean())
                    st.toast("Filled missing numeric values with mean.")
                
                if clean_missing_cat:
                    cat_cols = new_df.select_dtypes(include=['object']).columns
                    new_df[cat_cols] = new_df[cat_cols].fillna("Unknown")
                    st.toast("Filled missing categorical values with 'Unknown'.")
                
                st.session_state['unified_df'] = new_df
                st.rerun()

        # --- Visualization Report ---
        st.subheader("📊 Unified Data Report")
        
        tab_viz1, tab_viz2, tab_viz3 = st.tabs(["Source Distribution", "Missing Values", "Numeric Distributions"])
        
        with tab_viz1:
            if 'Source_File' in df.columns:
                source_counts = df['Source_File'].value_counts().reset_index()
                source_counts.columns = ['Source File', 'Count']
                fig_source = px.bar(source_counts, x='Source File', y='Count', title="Records per Source File", template="plotly_dark")
                st.plotly_chart(fig_source, width=True)
        
        with tab_viz2:
            # Calculate missing percentage
            missing_data = df.isnull().sum()
            missing_data = missing_data[missing_data > 0]
            if not missing_data.empty:
                fig_missing = px.bar(
                    x=missing_data.index, 
                    y=missing_data.values, 
                    title="Missing Values Count per Column",
                    labels={'x': 'Column', 'y': 'Missing Count'},
                    template="plotly_dark"
                )
                st.plotly_chart(fig_missing, width=True)
            else:
                st.info("No missing values found in the dataset.")

        with tab_viz3:
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if num_cols:
                selected_num_col = st.selectbox("Select Numeric Column to Visualize", num_cols)
                fig_dist = px.histogram(df, x=selected_num_col, title=f"Distribution of {selected_num_col}", template="plotly_dark")
                st.plotly_chart(fig_dist, width=True)
            else:
                st.warning("No numeric columns available.")

        # --- Save Section ---
        st.markdown("---")
        st.subheader("💾 Save & Export")
        if st.button("Save Unified Dataset to Disk"):
            output_path = os.path.join(data_dir, "unified_dataset.csv")
            df.to_csv(output_path, index=False)
            st.success(f"Saved to {output_path}")
            
            # File download
            with open(output_path, "rb") as f:
                st.download_button(
                    label="Download CSV",
                    data=f,
                    file_name="unified_dataset.csv",
                    mime="text/csv"
                )

def main():
    st.title("Data Profiling and Feature Engineering App")
    
    tabs = ["Profile Report", "Feature Engineering", "Dashboard", "Unified Data"]
    selected_tab = st.sidebar.selectbox("Select a tab", tabs)
    
    if selected_tab == "Profile Report":
        st.header("Profile Report")
        df = upload_file()
        if st.button("Generate Report"):
            generate_profile(df)
            if df is not None:
                st.session_state['df'] = df
        
        # Always show chat interface if df is loaded or even if not (but context won't be there)
        # Note: If df is in session state but not currently uploaded in file uploader trigger, we might miss it.
        # But 'df' variable works for current run.
        # Let's check session state for persistent df access for chat
        current_df = df if df is not None else st.session_state.get('df')
        
        st.markdown("---")
        chat_interface(current_df) # Pass Dataframe to Chat Interface
            
    elif selected_tab == "Feature Engineering":
        st.header("Feature Engineering")
        if 'df' in st.session_state:
            df = st.session_state['df']
            feature_engineering(df)
        else:
            st.warning("Please use the Profile Report screen first to upload data.")
            
    elif selected_tab == "Dashboard":
        dashboard_tab()
        
    elif selected_tab == "Unified Data":
        unified_data_tab()
        


if __name__ == "__main__":
    main()
