import os
import warnings
os.environ['CUDA_VISIBLE_DEVICES'] = '-1' # پاراستن لە کڕاش
warnings.filterwarnings("ignore")

import cv2
import numpy as np
from PIL import Image
import gradio as gr

try:
    from simple_lama_inpainting import SimpleLama
    simple_lama = SimpleLama()
except:
    simple_lama = None

print("🚀 خەریکی ئامادەکردنی کورد سەبتایتل مانگام...")

# ---------------------------------------------------------------------------
# فەنکشنی دژە-کڕاش بۆ دەرهێنانی ماسک
# ---------------------------------------------------------------------------
def extract_mask(input_data):
    try:
        if input_data is None: return None, None
        bg = input_data.get("background")
        if bg is None: return None, None
        
        bg_arr = np.array(bg)
        if len(bg_arr.shape) == 3 and bg_arr.shape[-1] == 4:
            bg_arr = cv2.cvtColor(bg_arr, cv2.COLOR_RGBA2RGB)
            
        mask = np.zeros(bg_arr.shape[:2], dtype=np.uint8)
        got_mask = False
        
        # ڕێگای یەکەم: وەرگرتنی ماسک لە چینی فڵچە (alpha channel)
        layers = input_data.get("layers", [])
        if layers and len(layers) > 0:
            layer_arr = np.array(layers[0])
            if len(layer_arr.shape) == 3 and layer_arr.shape[-1] == 4:
                layer_mask = layer_arr[:, :, 3]
                if cv2.countNonZero(layer_mask) > 0:
                    mask = layer_mask
                    got_mask = True
        
        # ڕێگای دووەم (پاڵپشت): ئەگەر چینەکە بەتاڵ بوو یان بەرەنگاری فۆرماتی
        # جیاواز بووینەوە، جیاوازی نێوان وێنەی کۆتایی (composite) و وێنەی
        # بنەڕەت (background) وەردەگرین - ئەمە بێ گرەوە بە فۆرماتی چینەکانەوە کار دەکات
        if not got_mask:
            composite = input_data.get("composite")
            if composite is not None:
                comp_arr = np.array(composite)
                if len(comp_arr.shape) == 3 and comp_arr.shape[-1] == 4:
                    comp_arr = cv2.cvtColor(comp_arr, cv2.COLOR_RGBA2RGB)
                if comp_arr.shape == bg_arr.shape:
                    diff = cv2.absdiff(comp_arr, bg_arr)
                    diff_gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
                    if cv2.countNonZero(diff_gray) > 0:
                        mask = diff_gray
        
        _, mask_binary = cv2.threshold(mask, 15, 255, cv2.THRESH_BINARY)
        return bg_arr, mask_binary
    except Exception as e:
        print(f"پارێزەری ماسک: {e}")
        return None, None

# ---------------------------------------------------------------------------
# فەنکشنی سپیکردنەوە بە AI
# ---------------------------------------------------------------------------
def ai_brush_clean(input_data):
    try:
        bg, mask = extract_mask(input_data)
        if bg is None: return None
        if cv2.countNonZero(mask) == 0:
            gr.Warning("تکایە سەرەتا بە فڵچەکە شوێنی دەقەکە دیاری بکە!")
            return bg
            
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.dilate(mask, kernel, iterations=2)
        
        if simple_lama is not None:
            result_pil = simple_lama(Image.fromarray(bg), Image.fromarray(mask).convert('L'))
            return np.array(result_pil)
        else:
            return cv2.inpaint(bg, mask, 3, cv2.INPAINT_TELEA)
    except Exception as e:
        print(f"هەڵە لە AI: {e}")
        if input_data and "background" in input_data: return np.array(input_data["background"])
        return None

# ---------------------------------------------------------------------------
# فەنکشنی بنەڕەتی پڕکردنەوە بە ڕەنگ - core logic بۆ هەردوو حاڵەت
# ---------------------------------------------------------------------------
def _fill_with_color(input_data, auto_sample, color_hex):
    bg, mask = extract_mask(input_data)
    if bg is None: return None
    if cv2.countNonZero(mask) == 0:
        gr.Warning("تکایە سەرەتا بە فڵچەکە شوێنی دەقەکە دیاری بکە!")
        return bg
        
    if auto_sample:
        # لە جیاتی سنووری چوارگۆشەیی دەوروبەری فڵچەکە (کە دەکرێت لە دەرەوەی
        # بازنەکە بکەوێتە ناو باکگراوندی تاریکی پانێڵەکە و ڕەنگەکە خەڵوێن بکات)،
        # تەنها یەک بازنەیەکی باریک لە چواردەوری خودی شوێنی فڵچەکە وەردەگرین.
        # ئەمە دڵنیامان دەکاتەوە کە هەمیشە لە ناو خودی بازنەی قسەکە (bubble)
        # دەمێنینەوە، تەنانەت ئەگەر فڵچەکە نزیکەی هەموو بازنەکە داپۆشیبێت.
        ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        dilated = cv2.dilate(mask, ring_kernel, iterations=3)
        ring_mask = cv2.bitwise_and(dilated, cv2.bitwise_not(mask))
        
        bg_pixels = bg[ring_mask > 0]
        
        # ئەگەر بازنەکە زۆر بچووک بوو (نزیکەی هیچ پیکسەڵێکی دیار نەدۆزرایەوە)،
        # وەک پاڵپشت سنووری چوارگۆشەیی کۆنی بەکاردەهێنین
        if len(bg_pixels) < 20:
            x, y, w, h = cv2.boundingRect(mask)
            pad = 10
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(bg.shape[1], x + w + pad), min(bg.shape[0], y + h + pad)
            roi_bg = bg[y1:y2, x1:x2]
            roi_mask = mask[y1:y2, x1:x2]
            bg_pixels = roi_bg[roi_mask == 0]
        
        if len(bg_pixels) > 0:
            # تێکڕای ڕەنگی دەوروبەر وەردەگرین
            median_color = np.median(bg_pixels, axis=0)
            gray_val = int(np.mean(median_color))
            
            # یاسای زێڕین: ئەگەر ڕووناکە بیبە بۆ سپی، ئەگەر تاریکە بیبە بۆ ڕەش!
            if gray_val > 200:
                color_tuple = (255, 255, 255) # تەواو سپی
            elif gray_val < 50:
                color_tuple = (0, 0, 0) # تەواو ڕەش
            else:
                color_tuple = (int(median_color[0]), int(median_color[1]), int(median_color[2]))
        else:
            color_tuple = (255, 255, 255)
    else:
        # ئەگەر بەکارهێنەر خۆی ڕەنگی دیاری کردبوو
        color_hex = color_hex.lstrip('#')
        r, g, b = tuple(int(color_hex[i:i+2], 16) for i in (0, 2, 4))
        color_tuple = (r, g, b)
        
    res = bg.copy()
    res[mask > 0] = color_tuple
    return res

# ---------------------------------------------------------------------------
# تابی ٢: تەنها خۆکارانە - هیچ ڕەنگ هەڵبژاردنێکی تێدا نییە
# ---------------------------------------------------------------------------
def auto_color_fill(input_data):
    try:
        return _fill_with_color(input_data, True, None)
    except Exception as e:
        print(f"هەڵە لە ڕەنگی خۆکار: {e}")
        if input_data and "background" in input_data: return np.array(input_data["background"])
        return None

# ---------------------------------------------------------------------------
# تابی ٣: تەنها دەستی - ڕەنگ هەڵبژاردن تێدایە
# ---------------------------------------------------------------------------
def manual_color_fill(input_data, color_hex):
    try:
        return _fill_with_color(input_data, False, color_hex)
    except Exception as e:
        print(f"هەڵە لە ڕەنگی دەستی: {e}")
        if input_data and "background" in input_data: return np.array(input_data["background"])
        return None

def reload_img(img):
    if img is None: return None
    return {"background": img, "layers": [], "composite": img}

# ---------------------------------------------------------------------------
# فەنکشنی هاوئاهەنگکردنی ڕەنگی فڵچە لەگەڵ ColorPicker (تابی دەستی)
# ---------------------------------------------------------------------------
def sync_brush_color(color_hex):
    if not color_hex:
        return gr.update()
    new_brush = gr.Brush(colors=[color_hex], color_mode="fixed", default_size=30)
    return gr.update(brush=new_brush)

# === دیزاینی ماڵپەڕەکە ===
custom_css = """
.gradio-container, .gr-markdown, .gr-button, span, p, h1, h2, h3, label {
    direction: rtl !important;
    text-align: right !important;
    font-family: 'Arial', sans-serif;
}
.center-text, .center-text h1, .center-text p {
    text-align: center !important;
    direction: rtl !important;
}
"""

brush = gr.Brush(colors=["#1E90FF"], color_mode="fixed", default_size=30)

with gr.Blocks(theme=gr.themes.Soft(), css=custom_css) as web_app:
    gr.Markdown("<div class='center-text'><h1 style='color: #4A90E2;'>✨ کورد سەبتایتل مانگا ✨</h1><p>باشترین توولی سپیکردنەوەی مانگا و مانهوا لە کوردستان</p></div>")
    
    with gr.Row():
        with gr.Column(scale=1):
            img_editor = gr.ImageEditor(type="numpy", brush=brush, label="وێنەکە لێرە دابنێ و دەقەکە بە فڵچە ڕەنگ بکە", height=600)
        
        with gr.Column(scale=1):
            with gr.Tabs():
                # تابی یەکەم: AI
                with gr.TabItem("🧠 ١. سپیکردنەوە بە AI"):
                    gr.Markdown("بۆ دەقەکانی سەر وێنە و باکگراوندی ئاڵۆز. AI باکگراوندەکەی بۆ دروست دەکاتەوە.")
                    ai_btn = gr.Button("🧠 سپیکردنەوە بە AI", variant="primary")
                    
                # تابی دووەم: خۆکارانە - هیچ هەڵبژاردنی ڕەنگ تێدا نییە
                with gr.TabItem("🎯 ٢. سپیکردنەوە بە بازنە (خۆکار)"):
                    gr.Markdown("خۆی ڕەنگی پشت دەقەکە (سپی، ڕەش یان هەر ڕەنگێکی تر) دەدۆزێتەوە و پڕی دەکاتەوە.")
                    auto_color_btn = gr.Button("🎯 سپیکردنەوەی خۆکار", variant="primary")
                    
                # تابی سێیەم: دەستی - ڕەنگ هەڵبژاردن تەنها لێرەیە
                with gr.TabItem("🎨 ٣. سپیکردنەوەی دەستی"):
                    gr.Markdown("بۆ ئەو بازنانەی دەتەوێت سەد لە سەد خۆت ڕەنگەکەی دیاری بکەیت.")
                    color_picker_tab3 = gr.ColorPicker(value="#FFFFFF", label="ڕەنگ هەڵبژێرە")
                    manual_color_btn = gr.Button("🎨 سپیکردنەوە بەم ڕەنگە", variant="primary")
            
            img_out = gr.Image(label="ئەنجامی (وێنە سپیکراوەکە)", interactive=False, format="jpeg", height=350)
            reload_btn = gr.Button("🔄 بیگەڕێنەوە بۆ وێنەهێنەرەکە بۆ بەردەوامبوون", variant="secondary")

    # گرێدانی دوگمەکان
    ai_btn.click(fn=ai_brush_clean, inputs=[img_editor], outputs=img_out)
    
    # تابی دووەم: خۆکارانە تەنها
    auto_color_btn.click(fn=auto_color_fill, inputs=[img_editor], outputs=img_out)
    
    # تابی سێیەم: دەستی تەنها
    manual_color_btn.click(fn=manual_color_fill, inputs=[img_editor, color_picker_tab3], outputs=img_out)
    
    reload_btn.click(fn=reload_img, inputs=img_out, outputs=img_editor)
    
    # هاوئاهەنگکردنی ڕەنگی فڵچە لەگەڵ ڕەنگی هەڵبژێردراو (تابی دەستی)
    color_picker_tab3.change(fn=sync_brush_color, inputs=color_picker_tab3, outputs=img_editor)

if __name__ == "__main__":
    print("🚀 کورد سەبتایتل مانگا ئامادەیە...")
    web_app.launch(inbrowser=True)
