import os
import urllib.request
from detect import run


SAMPLE_URL = 'https://ultralytics.com/images/zidane.jpg'


def download_image(url, target='sample.jpg'):
    urllib.request.urlretrieve(url, target)
    return target


def main():
    os.makedirs('outputs', exist_ok=True)
    img = download_image(SAMPLE_URL, 'sample.jpg')
    print('Downloaded sample to', img)
    run(img, out_dir='outputs')


if __name__ == '__main__':
    main()
