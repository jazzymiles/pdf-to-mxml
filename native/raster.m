#include <CoreGraphics/CoreGraphics.h>
#include <CoreFoundation/CoreFoundation.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int render_bitmap(CGPDFPageRef page, CGContextRef *out_bitmap) {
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
    // Quartz's page-fitting transform can centre a native-size page without
    // upscaling it. Apply the raster resolution separately in user space.
    CGRect output_rect = CGRectMake(0, 0, width, height);
    CGContextScaleCTM(bitmap, (CGFloat)w / width, (CGFloat)h / height);
    CGContextConcatCTM(bitmap, CGPDFPageGetDrawingTransform(page, kCGPDFCropBox, output_rect, 0, false));
    CGContextDrawPDFPage(bitmap, page);
    CGContextFlush(bitmap);
    *out_bitmap = bitmap;
    return 0;
}

int mxml_open_pdf(const char *input, CGPDFDocumentRef *out_doc, size_t *pages) {
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)input, strlen(input), false);
    if (!url) return 1;
    CGPDFDocumentRef doc = CGPDFDocumentCreateWithURL(url);
    CFRelease(url);
    if (!doc) return 1;
    int status = 0;
    size_t count = CGPDFDocumentGetNumberOfPages(doc);
    if (!CGPDFDocumentIsUnlocked(doc)) status = 2;
    else if (count == 0) status = 3;
    if (status) { CGPDFDocumentRelease(doc); return status; }
    *pages = count;
    *out_doc = doc;
    return 0;
}

const uint8_t *mxml_gray_page(CGPDFDocumentRef doc, size_t page_number,
                              CGContextRef *bitmap, size_t *width, size_t *height) {
    if (render_bitmap(CGPDFDocumentGetPage(doc, page_number), bitmap)) return NULL;
    *width = CGBitmapContextGetWidth(*bitmap);
    *height = CGBitmapContextGetHeight(*bitmap);
    return CGBitmapContextGetData(*bitmap);
}
