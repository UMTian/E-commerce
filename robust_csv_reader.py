import pandas as pd
import csv

def read_csv_robust(file_path):
    """
    Robust CSV reader that handles various parsing issues
    """
    try:
        # First try with standard pandas reading
        df = pd.read_csv(file_path)
        print(f"Successfully read CSV with {len(df.columns)} columns")
        return df
    except pd.errors.ParserError as e:
        print(f"Parser error: {e}")
        print("Trying alternative reading methods...")
        
        try:
            # Try with different quoting options
            df = pd.read_csv(file_path, quoting=csv.QUOTE_ALL, escapechar='\\', on_bad_lines='skip')
            print(f"Successfully read CSV with quoting=QUOTE_ALL, {len(df.columns)} columns")
            return df
        except Exception as e2:
            print(f"Second attempt failed: {e2}")
            
            try:
                # Try with different delimiter detection
                df = pd.read_csv(file_path, sep=None, engine='python', on_bad_lines='skip')
                print(f"Successfully read CSV with engine='python', {len(df.columns)} columns")
                return df
            except Exception as e3:
                print(f"Third attempt failed: {e3}")
                
                try:
                    # Last resort: manual reading with error handling
                    print("Attempting manual CSV reading...")
                    rows = []
                    with open(file_path, 'r', encoding='utf-8') as file:
                        csv_reader = csv.reader(file, quoting=csv.QUOTE_ALL)
                        for i, row in enumerate(csv_reader):
                            if i == 0:  # Header row
                                headers = row
                                print(f"Headers found: {len(headers)} columns")
                                print(f"Header names: {headers}")
                            else:
                                # Ensure all rows have the same number of columns
                                if len(row) == len(headers):
                                    rows.append(row)
                                else:
                                    # Pad or truncate row to match header length
                                    if len(row) < len(headers):
                                        row.extend([''] * (len(headers) - len(row)))
                                    else:
                                        row = row[:len(headers)]
                                    rows.append(row)
                                    
                                # Debug: show problematic rows
                                if i < 5:  # Show first 5 rows for debugging
                                    print(f"Row {i}: {len(row)} columns - {row[:3]}...")
                    
                    df = pd.DataFrame(rows, columns=headers)
                    print(f"Successfully read CSV manually with {len(df.columns)} columns")
                    print(f"Dataset shape: {df.shape}")
                    return df
                    
                except Exception as e4:
                    print(f"All attempts failed: {e4}")
                    raise Exception("Unable to read CSV file with any method")

if __name__ == "__main__":
    # Test the robust reader
    try:
        df = read_csv_robust('ebay_dataset_fully_cleaned.csv')
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print("First few rows:")
        print(df.head())
        
        # Check for any data type issues
        print("\nData types:")
        print(df.dtypes)
        
        # Check for any problematic values in Price column
        if 'Price' in df.columns:
            print("\nPrice column sample values:")
            print(df['Price'].value_counts().head(10))
            
    except Exception as e:
        print(f"Failed to read CSV: {e}")
