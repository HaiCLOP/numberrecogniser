import tkinter as tk
from tkinter import ttk
import torch
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from model import DigitCNN 

# --- CONFIGURATION ---
THEME_BG = "#0f0f0f"       # Deep Black
THEME_FG = "#00e5ff"       # Cyber Cyan
THEME_ACCENT = "#ff0055"   # Neon Red
FONT_MAIN = ("Consolas", 12)
FONT_HEADER = ("Consolas", 16, "bold")
DEVICE = torch.device("cpu") # CPU is sufficient for single image inference

class NeuralHUD:
    def __init__(self, root):
        self.root = root
        self.root.title("NEURAL ENGINE v1.0")
        self.root.geometry("1100x600")
        self.root.configure(bg=THEME_BG)

        # Load the Brain
        self.model = DigitCNN().to(DEVICE)
        self.load_model()
        self.model.eval()

        # Image State
        self.image = Image.new("L", (200, 200), 0)  # Blank black image
        self.draw_handle = ImageDraw.Draw(self.image)

        # Setup Layout
        self.setup_ui()

    def load_model(self):
        try:
            self.model.load_state_dict(torch.load("digit_recognizer_model.pth", map_location=DEVICE, weights_only=True))
            print(">> SYSTEM: NEURAL MODEL LOADED.")
        except FileNotFoundError:
            print(">> SYSTEM CRITICAL: Model not found. Please run main.py first!")

    def setup_ui(self):
        # 1. HEADER
        header_frame = tk.Frame(self.root, bg=THEME_BG)
        header_frame.pack(fill="x", pady=10)
        tk.Label(header_frame, text="Running Logic: CNN // Architecture: LeNet-5 // Status: ONLINE", 
                 fg=THEME_FG, bg=THEME_BG, font=("Consolas", 10)).pack()

        # 2. MAIN CONTAINER
        main_frame = tk.Frame(self.root, bg=THEME_BG)
        main_frame.pack(fill="both", expand=True, padx=20, pady=10)

        # --- LEFT PANEL: INPUT ---
        left_panel = tk.Frame(main_frame, bg=THEME_BG, highlightbackground=THEME_FG, highlightthickness=1)
        left_panel.pack(side="left", fill="y", padx=10)
        
        tk.Label(left_panel, text="[ SENSOR INPUT ]", fg=THEME_FG, bg=THEME_BG, font=FONT_HEADER).pack(pady=10)
        
        # Drawing Canvas
        self.canvas = tk.Canvas(left_panel, width=200, height=200, bg="black", cursor="cross")
        self.canvas.pack(padx=20, pady=10)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.process_image) 

        # Controls
        btn_clear = tk.Button(left_panel, text=":: RESET SENSOR ::", bg=THEME_ACCENT, fg="white", 
                              font=FONT_MAIN, relief="flat", command=self.clear_canvas)
        btn_clear.pack(pady=20, fill="x", padx=20)

        # Prediction Label
        self.lbl_pred = tk.Label(left_panel, text="PREDICTION: --", fg=THEME_FG, bg=THEME_BG, font=("Consolas", 24, "bold"))
        self.lbl_pred.pack(pady=10)

        # --- CENTER PANEL: PROBABILITIES ---
        center_panel = tk.Frame(main_frame, bg=THEME_BG)
        center_panel.pack(side="left", fill="both", expand=True, padx=10)
        
        tk.Label(center_panel, text="[ PROBABILITY DISTRIBUTION ]", fg=THEME_FG, bg=THEME_BG, font=FONT_HEADER).pack(pady=10)
        
        # Configure style once outside the loop
        style = ttk.Style()
        style.theme_use('default')
        style.configure("Cyan.Horizontal.TProgressbar", background=THEME_FG, troughcolor="#222")
        
        self.bars = []
        for i in range(10):
            frame = tk.Frame(center_panel, bg=THEME_BG)
            frame.pack(fill="x", pady=5)
            
            lbl = tk.Label(frame, text=f"{i} :", fg="white", bg=THEME_BG, font=FONT_MAIN, width=3)
            lbl.pack(side="left")
            
            bar = ttk.Progressbar(frame, style="Cyan.Horizontal.TProgressbar", length=200, mode="determinate")
            bar.pack(side="left", fill="x", expand=True, padx=5)
            self.bars.append(bar)

        # --- RIGHT PANEL: NEURAL VISUALIZATION ---
        right_panel = tk.Frame(main_frame, bg=THEME_BG, highlightbackground=THEME_FG, highlightthickness=1)
        right_panel.pack(side="right", fill="both", expand=True, padx=10)
        
        tk.Label(right_panel, text="[ INTERNAL LAYER 1 ]", fg=THEME_FG, bg=THEME_BG, font=FONT_HEADER).pack(pady=10)

        # Embed Matplotlib Figure
        self.fig, self.ax = plt.subplots(4, 8, figsize=(5, 4))
        self.fig.patch.set_facecolor(THEME_BG)
        
        for ax in self.ax.flat:
            ax.axis('off')
            ax.set_facecolor(THEME_BG)

        self.chart = FigureCanvasTkAgg(self.fig, right_panel)
        self.chart.get_tk_widget().pack(fill="both", expand=True)

    def paint(self, event):
        # Draw on screen with thicker brush for better recognition
        brush_size = 8
        x1, y1 = (event.x - brush_size), (event.y - brush_size)
        x2, y2 = (event.x + brush_size), (event.y + brush_size)
        self.canvas.create_oval(x1, y1, x2, y2, fill="white", outline="white")
        self.draw_handle.ellipse([x1, y1, x2, y2], fill=255, outline=255)

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (200, 200), 0)
        self.draw_handle = ImageDraw.Draw(self.image)
        self.lbl_pred.config(text="PREDICTION: --")
        for bar in self.bars:
            bar['value'] = 0
        
        # Clear charts
        for ax in self.ax.flat:
            ax.clear()
            ax.axis('off')
            ax.set_facecolor(THEME_BG)
        self.chart.draw()

    def process_image(self, event=None):
        # Preprocessing to match MNIST format
        img_resized = self.image.resize((28, 28))
        img_array = np.array(img_resized, dtype=np.float32)
        img_array = img_array / 255.0 
        
        input_tensor = torch.tensor(img_array).unsqueeze(0).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            # Get Features
            features = self.model.features[0](input_tensor)
            features = torch.relu(features)
            
            # Get Prediction
            output = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(output, dim=1)[0]
            prediction = torch.argmax(probabilities).item()

        self.lbl_pred.config(text=f"PREDICTION: {prediction}")
        
        for i, prob in enumerate(probabilities):
            self.bars[i]['value'] = prob.item() * 100

        # Update Brain Scan
        feature_maps = features.squeeze(0).cpu().numpy()
        for i, ax in enumerate(self.ax.flat):
            if i < 32:
                ax.clear()
                ax.imshow(feature_maps[i], cmap='inferno') # 'inferno' looks cooler
                ax.axis('off')
        
        self.chart.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = NeuralHUD(root)
    root.mainloop()