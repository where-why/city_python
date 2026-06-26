import os
import requests

# 图片链接列表
image_urls = [
    'https://vcg02.cfp.cn/creative/vcg/nowater800/new/VCG211407675155.jpg',
    'https://vcg02.cfp.cn/creative/vcg/nowater800/new/VCG41N1362242012.jpg',
    'https://vcg05.cfp.cn/creative/vcg/nowater800/new/VCG211395832427.jpg',
    'https://vcg02.cfp.cn/creative/vcg/nowater800/new/VCG211305289319.jpg',
    'https://vcg05.cfp.cn/creative/vcg/nowater800/new/VCG211433785889.jpg',
    'https://vcg05.cfp.cn/creative/vcg/nowater800/new/VCG211539996624.jpg',
    'https://vcg05.cfp.cn/creative/vcg/nowater800/new/VCG211396076245.jpg',
    'https://vcg05.cfp.cn/creative/vcg/nowater800/new/VCG211306637502.jpg'
]

# 创建 img 文件夹（如果不存在）
save_dir = 'img'
os.makedirs(save_dir, exist_ok=True)

# 下载每张图片
for url in image_urls:
    response = requests.get(url, stream=True)
    if response.status_code == 200:
        # 获取文件名
        filename = os.path.join(save_dir, os.path.basename(url))
        with open(filename, 'wb') as f:
            for chunk in response.iter_content(1024):
                f.write(chunk)
        print(f"Downloaded: {filename}")
    else:
        print(f"Failed to download: {url} (Status code: {response.status_code})")