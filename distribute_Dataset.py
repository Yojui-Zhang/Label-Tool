import os
import random
import shutil

def split_dataset(image_dir, label_dir, output_dir, ratio=0.8):
    """
    讀取圖片與對應標註，依比例隨機打亂分配至兩個資料夾組合（共4個資料夾）
    """
    # 定義 4 個目標資料夾路徑
    set1_img_dir = os.path.join(output_dir, 'set1', 'images')
    set1_lbl_dir = os.path.join(output_dir, 'set1', 'labels')
    set2_img_dir = os.path.join(output_dir, 'set2', 'images')
    set2_lbl_dir = os.path.join(output_dir, 'set2', 'labels')
    
    # 自動建立 4 個目標資料夾
    for folder in [set1_img_dir, set1_lbl_dir, set2_img_dir, set2_lbl_dir]:
        os.makedirs(folder, exist_ok=True)
    
    # 1. 讀取所有 jpg 圖片（忽略大小寫）
    images = [f for f in os.listdir(image_dir) if f.lower().endswith('.jpg')]
    
    # 2. 嚴格比對主檔名，建立圖片與標註的配對
    valid_pairs = []
    for img in images:
        base_name = os.path.splitext(img)[0]
        lbl = base_name + '.txt'
        lbl_path = os.path.join(label_dir, lbl)
        
        # 確保 txt 檔案存在才進行配對
        if os.path.exists(lbl_path):
            valid_pairs.append((img, lbl))
        else:
            print(f"提示：圖片 {img} 未在 labels 資料夾中找到對應的 {lbl}，已自動跳過。")
            
    if not valid_pairs:
        print("錯誤：沒有找到任何成對的圖片與標註檔案！請檢查路徑與主檔名是否一致。")
        return
        
    # 3. 完全隨機打亂配對組合，確保圖文不會錯配
    random.shuffle(valid_pairs)
    
    # 4. 根據比例計算切分索引
    split_idx = int(len(valid_pairs) * ratio)
    set1_pairs = valid_pairs[:split_idx]
    set2_pairs = valid_pairs[split_idx:]
    
    # 5. 檔案複製輔助函式
    def copy_files(pairs, target_img, target_lbl):
        for img, lbl in pairs:
            shutil.copy(os.path.join(image_dir, img), os.path.join(target_img, img))
            shutil.copy(os.path.join(label_dir, lbl), os.path.join(target_lbl, lbl))
            
    # 執行分配與複製
    copy_files(set1_pairs, set1_img_dir, set1_lbl_dir)
    copy_files(set2_pairs, set2_img_dir, set2_lbl_dir)
    
    print("\n[資料集切分完成報告]")
    print(f"原始成功配對總數: {len(valid_pairs)} 組")
    print(f"第一組 (比例 {ratio*100}%): 圖片與標註各 {len(set1_pairs)} 個 -> 輸出至 {set1_img_dir} 與 {set1_lbl_dir}")
    print(f"第二組 (比例 {(1-ratio)*100:.0f}%): 圖片與標註各 {len(set2_pairs)} 個 -> 輸出至 {set2_img_dir} 與 {set2_lbl_dir}")

if __name__ == '__main__':
    # --- 參數設定區 ---
    IMAGE_DIR = './images'       # 原始圖片來源資料夾
    LABEL_DIR = './labels'       # 原始標註來源資料夾
    OUTPUT_DIR = './split_data'  # 分配後的輸出根目錄（會自動產生 set1 與 set2 子資料夾）
    SPLIT_RATIO = 0.4            # 分配給第一組的數量比例（剩餘的 0.2 自動歸為第二組）
    # ------------------
    
    split_dataset(IMAGE_DIR, LABEL_DIR, OUTPUT_DIR, SPLIT_RATIO)
