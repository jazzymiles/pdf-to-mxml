#include <CoreGraphics/CoreGraphics.h>
#include <CoreFoundation/CoreFoundation.h>
#include <ImageIO/ImageIO.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    CGPDFDocumentRef pdf;
    CGImageSourceRef image_source;
    size_t count;
} MxmlDocument;

static int render_pdf_bitmap(CGPDFPageRef page, CGContextRef *out_bitmap) {
    if (!page) return 4;
    CGRect box = CGRectStandardize(CGPDFPageGetBoxRect(page, kCGPDFCropBox));
    int angle = CGPDFPageGetRotationAngle(page) % 180;
    CGFloat width = angle ? box.size.height : box.size.width;
    CGFloat height = angle ? box.size.width : box.size.height;
    if (!isfinite(width) || !isfinite(height) || width <= 0 || height <= 0) return 4;

    // Target 300 dpi; cap each page to 24 megapixels and each dimension to 8000.
    CGFloat scale = fmin(300.0 / 72.0, fmin(8000.0 / width, 8000.0 / height));
    scale = fmin(scale, sqrt((24000000.0 / width) / height));
    if (!isfinite(scale) || scale <= 0) return 4;
    size_t w = (size_t)fmax(1.0, floor(width * scale + 0.5));
    size_t h = (size_t)fmax(1.0, floor(height * scale + 0.5));
    CGColorSpaceRef grey = CGColorSpaceCreateDeviceGray();
    if (!grey) return 5;
    CGContextRef bitmap = CGBitmapContextCreate(NULL, w, h, 8, w, grey, (CGBitmapInfo)kCGImageAlphaNone);
    CGColorSpaceRelease(grey);
    if (!bitmap) return 5;
    CGRect bounds = CGRectMake(0, 0, w, h);
    CGContextSetGrayFillColor(bitmap, 1, 1);
    CGContextFillRect(bitmap, bounds);
    CGContextSetInterpolationQuality(bitmap, kCGInterpolationHigh);
    CGRect output_rect = CGRectMake(0, 0, width, height);
    CGContextScaleCTM(bitmap, (CGFloat)w / width, (CGFloat)h / height);
    CGContextConcatCTM(bitmap, CGPDFPageGetDrawingTransform(page, kCGPDFCropBox, output_rect, 0, false));
    CGContextDrawPDFPage(bitmap, page);
    CGContextFlush(bitmap);
    *out_bitmap = bitmap;
    return 0;
}

static void normalize_dark_mode_bitmap(uint8_t *buf, size_t total) {
    if (!buf || total < 64) return;
    size_t step = total / 4096;
    if (step < 1) step = 1;
    size_t samples = 0, dark = 0, bright = 0;
    for (size_t i = 0; i < total; i += step) {
        uint8_t v = buf[i];
        samples++;
        if (v < 70) dark++;
        else if (v > 165) bright++;
    }
    // Invert dark-mode screenshots (dark background covering >68% of area with light notation).
    if (samples > 0 && dark * 100 > samples * 68 && bright * 200 >= samples) {
        for (size_t i = 0; i < total; i++) {
            buf[i] = (uint8_t)(255 - buf[i]);
        }
    }
}

static int render_image_bitmap(CGImageSourceRef src, size_t count, size_t page_number, CGContextRef *out_bitmap) {
    if (!src || page_number == 0 || page_number > count) return 4;
    size_t index = (count > 1) ? (page_number - 1) : CGImageSourceGetPrimaryImageIndex(src);
    if (index >= CGImageSourceGetCount(src)) index = 0;

    int max_px = 8000;
    CFNumberRef max_num = CFNumberCreate(NULL, kCFNumberIntType, &max_px);
    const void *keys[] = {
        kCGImageSourceCreateThumbnailFromImageAlways,
        kCGImageSourceCreateThumbnailWithTransform,
        kCGImageSourceThumbnailMaxPixelSize,
        kCGImageSourceShouldCacheImmediately
    };
    const void *vals[] = { kCFBooleanTrue, kCFBooleanTrue, max_num, kCFBooleanTrue };
    CFDictionaryRef opts = CFDictionaryCreate(
        NULL, keys, vals, 4, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks
    );
    CGImageRef image = CGImageSourceCreateThumbnailAtIndex(src, index, opts);
    if (opts) CFRelease(opts);
    if (max_num) CFRelease(max_num);
    if (!image) {
        image = CGImageSourceCreateImageAtIndex(src, index, NULL);
    }
    if (!image) return 4;

    CGFloat iw = (CGFloat)CGImageGetWidth(image);
    CGFloat ih = (CGFloat)CGImageGetHeight(image);
    if (iw <= 0 || ih <= 0) {
        CGImageRelease(image);
        return 4;
    }

    // Upscale low-resolution screenshots smoothly toward ~300-dpi width while capping at 24 MP / 8000px.
    CGFloat scale = fmin(2.25, fmax(1.0, 1850.0 / iw));
    scale = fmin(scale, fmin(8000.0 / iw, 8000.0 / ih));
    scale = fmin(scale, sqrt((24000000.0 / iw) / ih));
    size_t w = (size_t)fmax(1.0, floor(iw * scale + 0.5));
    size_t h = (size_t)fmax(1.0, floor(ih * scale + 0.5));

    CGColorSpaceRef grey = CGColorSpaceCreateDeviceGray();
    if (!grey) {
        CGImageRelease(image);
        return 5;
    }
    CGContextRef bitmap = CGBitmapContextCreate(NULL, w, h, 8, w, grey, (CGBitmapInfo)kCGImageAlphaNone);
    CGColorSpaceRelease(grey);
    if (!bitmap) {
        CGImageRelease(image);
        return 5;
    }

    CGRect bounds = CGRectMake(0, 0, w, h);
    // Fill white first so transparent PNG/WebP/GIF/AVIF backgrounds render on white paper.
    CGContextSetGrayFillColor(bitmap, 1, 1);
    CGContextFillRect(bitmap, bounds);
    CGContextSetInterpolationQuality(bitmap, kCGInterpolationHigh);
    CGContextDrawImage(bitmap, bounds, image);
    CGContextFlush(bitmap);
    CGImageRelease(image);

    uint8_t *data = (uint8_t *)CGBitmapContextGetData(bitmap);
    normalize_dark_mode_bitmap(data, w * h);
    *out_bitmap = bitmap;
    return 0;
}

static bool has_pdf_header(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    char buf[1024];
    size_t n = fread(buf, 1, sizeof(buf), fp);
    fclose(fp);
    if (n < 5) return false;
    for (size_t i = 0; i + 5 <= n; i++) {
        if (memcmp(buf + i, "%PDF-", 5) == 0) return true;
    }
    return false;
}

int mxml_open_document(const char *input, MxmlDocument **out_doc, size_t *pages) {
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)input, strlen(input), false);
    if (!url) return 1;

    CGPDFDocumentRef pdf = has_pdf_header(input) ? CGPDFDocumentCreateWithURL(url) : NULL;
    if (pdf) {
        CFRelease(url);
        int status = 0;
        size_t count = CGPDFDocumentGetNumberOfPages(pdf);
        if (!CGPDFDocumentIsUnlocked(pdf)) status = 2;
        else if (count == 0) status = 3;
        if (status) {
            CGPDFDocumentRelease(pdf);
            return status;
        }
        MxmlDocument *doc = (MxmlDocument *)calloc(1, sizeof(MxmlDocument));
        if (!doc) {
            CGPDFDocumentRelease(pdf);
            return 5;
        }
        doc->pdf = pdf;
        doc->count = count;
        *pages = count;
        *out_doc = doc;
        return 0;
    }

    CGImageSourceRef src = CGImageSourceCreateWithURL(url, NULL);
    CFRelease(url);
    if (!src) return 1;

    CFStringRef uti = CGImageSourceGetType(src);
    size_t raw_count = CGImageSourceGetCount(src);
    if (!uti || raw_count == 0 || CFEqual(uti, CFSTR("com.adobe.pdf"))) {
        CFRelease(src);
        return 1;
    }
    // Multi-page TIFF scans contain real pages; other multi-frame containers (animated GIF / Live HEIC)
    // expose animation frames or auxiliary depth maps, so read only the primary image.
    size_t count = CFEqual(uti, CFSTR("public.tiff")) ? raw_count : 1;

    MxmlDocument *doc = (MxmlDocument *)calloc(1, sizeof(MxmlDocument));
    if (!doc) {
        CFRelease(src);
        return 5;
    }
    doc->image_source = src;
    doc->count = count;
    *pages = count;
    *out_doc = doc;
    return 0;
}

void mxml_close_document(MxmlDocument *doc) {
    if (!doc) return;
    if (doc->pdf) CGPDFDocumentRelease(doc->pdf);
    if (doc->image_source) CFRelease(doc->image_source);
    free(doc);
}

const uint8_t *mxml_gray_page(MxmlDocument *doc, size_t page_number,
                              CGContextRef *bitmap, size_t *width, size_t *height) {
    if (!doc) return NULL;
    int err = doc->pdf
        ? render_pdf_bitmap(CGPDFDocumentGetPage(doc->pdf, page_number), bitmap)
        : render_image_bitmap(doc->image_source, doc->count, page_number, bitmap);
    if (err) return NULL;
    *width = CGBitmapContextGetWidth(*bitmap);
    *height = CGBitmapContextGetHeight(*bitmap);
    return CGBitmapContextGetData(*bitmap);
}
