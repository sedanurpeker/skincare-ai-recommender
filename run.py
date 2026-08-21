import os
import sys

def main():
    # Streamlit'i Python'dan başlat
    try:
        from streamlit.web import cli as stcli
    except Exception as e:
        print("Streamlit import edilemedi. requirements.txt kurulu mu? Hata:", e)
        sys.exit(1)

    app_path = os.path.join(os.path.dirname(__file__), "src", "app.py")
    sys.argv = ["streamlit", "run", app_path]
    sys.exit(stcli.main())

if __name__ == "__main__":
    main()
