#import <AppKit/AppKit.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

// English copy doubles as the fallback when the executable is run outside a bundle.
static NSString *L(NSString *english) {
    return [NSBundle.mainBundle localizedStringForKey:english value:english table:@"Localizable"];
}

_Bool mxml_uses_russian(void) {
    @autoreleasepool {
        NSBundle *bundle = NSBundle.mainBundle;
        NSString *language = bundle.preferredLocalizations.firstObject;
        if (![bundle.bundleURL.pathExtension.lowercaseString isEqualToString:@"app"]) {
            language = [NSBundle preferredLocalizationsFromArray:@[@"en", @"ru"]
                forPreferences:NSLocale.preferredLanguages].firstObject;
        }
        return [language isEqualToString:@"ru"];
    }
}

typedef uint8_t (*ProgressCallback)(void *, size_t, size_t, uint8_t);
typedef char *(*Convert)(const char *, const char *, uint8_t, ProgressCallback, void *, uint8_t *, char **);
typedef void (*FreeMessage)(char *);

static BOOL isSupportedScoreURL(NSURL *url) {
    if (!url || !url.isFileURL) return NO;
    BOOL isDir = NO;
    if (![NSFileManager.defaultManager fileExistsAtPath:url.path isDirectory:&isDir] || isDir) return NO;
    NSString *ext = url.pathExtension.lowercaseString;
    if (ext.length == 0) return NO;
    UTType *type = [UTType typeWithFilenameExtension:ext];
    if (type && ([type conformsToType:UTTypePDF] || [type conformsToType:UTTypeImage])) return YES;
    static NSSet<NSString *> *extra = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        extra = [NSSet setWithArray:@[
            @"pdf", @"png", @"jpg", @"jpeg", @"jpe", @"jfif", @"webp", @"heic", @"heif",
            @"avif", @"tif", @"tiff", @"bmp", @"gif", @"jp2", @"j2k", @"psd", @"tga",
            @"ico", @"pbm", @"pgm", @"ppm", @"pnm", @"exr", @"qoi"
        ]];
    });
    return [extra containsObject:ext];
}

@interface PDFDropView : NSView <NSDraggingDestination>
@property(copy) BOOL (^canChoose)(void);
@property(copy) void (^choose)(NSURL *);
@end
@implementation PDFDropView
- (NSURL *)scoreURL:(id<NSDraggingInfo>)sender {
    NSArray *urls = [sender.draggingPasteboard readObjectsForClasses:@[NSURL.class]
        options:@{NSPasteboardURLReadingFileURLsOnlyKey: @YES}];
    if (urls.count != 1) return nil;
    NSURL *url = urls.firstObject;
    return isSupportedScoreURL(url) ? url : nil;
}
- (NSDragOperation)draggingEntered:(id<NSDraggingInfo>)sender {
    return self.canChoose() && [self scoreURL:sender] ? NSDragOperationCopy : NSDragOperationNone;
}
- (BOOL)performDragOperation:(id<NSDraggingInfo>)sender {
    NSURL *url = [self scoreURL:sender];
    if (!self.canChoose() || !url) return NO;
    self.choose(url);
    return YES;
}
@end

@interface ScoreWindow : NSObject <NSApplicationDelegate, NSWindowDelegate, NSOpenSavePanelDelegate>
@property(strong) NSWindow *window;
@property(strong) NSURL *input;
@property(strong) NSURL *result;
@property(strong) NSTextField *filename;
@property(strong) NSTextField *status;
@property(strong) NSPopUpButton *format;
@property(strong) NSButton *photoMode;
@property(strong) NSButton *choose;
@property(strong) NSButton *start;
@property(strong) NSButton *cancel;
@property BOOL cancelRequested;
@property(strong) NSButton *reveal;
@property(strong) NSButton *review;
@property(copy) NSString *warnings;
@property(strong) NSProgressIndicator *spinner;
@property BOOL busy;
@property BOOL closeWhenDone;
@property Convert convert;
@property FreeMessage freeMessage;
@end

// Conversion runs on a worker. Serializing this callback on the main queue
// makes an accepted cancellation and the final publish mutually exclusive.
static uint8_t updateProgress(void *context, size_t page, size_t total, uint8_t stage) {
    ScoreWindow *controller = (__bridge ScoreWindow *)context;
    __block BOOL proceed = NO;
    dispatch_sync(dispatch_get_main_queue(), ^{
        if (controller.cancelRequested) return;
        proceed = YES;
        if (stage == 0) {
            controller.status.stringValue = [NSString stringWithFormat:L(@"Recognizing page %zu of %zu"), page, total];
        } else {
            controller.status.stringValue = L(@"Saving score…");
            if (stage == 2) controller.cancel.enabled = NO;
        }
    });
    return proceed;
}

@implementation ScoreWindow

- (void)selectInput:(NSURL *)url {
    self.input = url;
    self.filename.stringValue = url.lastPathComponent;
    self.filename.toolTip = url.path;
    self.start.enabled = YES;
    self.status.stringValue = @"";
    self.result = nil;
    self.reveal.hidden = YES;
    self.review.hidden = YES;
    self.warnings = nil;
}

- (BOOL)application:(NSApplication *)sender openFile:(NSString *)path {
    NSURL *url = [NSURL fileURLWithPath:path];
    if (self.busy || self.window.attachedSheet || !isSupportedScoreURL(url)) return NO;
    [self selectInput:url];
    [self.window makeKeyAndOrderFront:nil];
    return YES;
}

- (NSTextField *)label:(NSString *)value size:(CGFloat)size weight:(NSFontWeight)weight {
    NSTextField *label = [NSTextField labelWithString:value];
    label.font = [NSFont systemFontOfSize:size weight:weight];
    return label;
}

- (void)place:(NSView *)view x:(CGFloat)x y:(CGFloat)y w:(CGFloat)w h:(CGFloat)h {
    view.frame = NSMakeRect(x, y, w, h);
    [self.window.contentView addSubview:view];
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    self.window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 550, 286)
        styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable
        backing:NSBackingStoreBuffered defer:NO];
    self.window.title = @"PDF → MusicXML";
    self.window.subtitle = NSBundle.mainBundle.infoDictionary[@"CFBundleShortVersionString"] ?: @"";
    self.window.releasedWhenClosed = NO;
    self.window.delegate = self;
    PDFDropView *drop = [[PDFDropView alloc] initWithFrame:self.window.contentView.bounds];
    __weak ScoreWindow *weakSelf = self;
    drop.canChoose = ^BOOL{ return !weakSelf.busy && !weakSelf.window.attachedSheet; };
    drop.choose = ^(NSURL *url){ [weakSelf selectInput:url]; };
    [drop registerForDraggedTypes:@[NSPasteboardTypeFileURL]];
    self.window.contentView = drop;
    [self place:[self label:L(@"Source PDF or image") size:13 weight:NSFontWeightSemibold] x:24 y:247 w:430 h:20];
    self.filename = [self label:L(@"Drop a sheet music PDF or image here") size:14 weight:NSFontWeightRegular];
    self.filename.lineBreakMode = NSLineBreakByTruncatingMiddle;
    [self place:self.filename x:24 y:212 w:340 h:24];
    self.choose = [NSButton buttonWithTitle:L(@"Choose File…") target:self action:@selector(choosePDF:)];
    [self place:self.choose x:380 y:209 w:148 h:32];

    [self place:[self label:L(@"Save as") size:13 weight:NSFontWeightSemibold] x:24 y:163 w:120 h:21];
    self.format = [[NSPopUpButton alloc] initWithFrame:NSZeroRect pullsDown:NO];
    [self.format addItemsWithTitles:@[@"MusicXML (.mxml)", @"MusicXML (.musicxml)", L(@"Compressed MusicXML (.mxl)"), L(@"Guitar Pro 5 (.gp5)")]];
    [self place:self.format x:147 y:158 w:247 h:31];

    self.photoMode = [NSButton checkboxWithTitle:L(@"Enhance photographed pages") target:nil action:NULL];
    self.photoMode.state = NSControlStateValueOff;
    [self place:self.photoMode x:24 y:119 w:470 h:23];
    NSTextField *hint = [self label:L(@"Corrects uneven lighting and page perspective.") size:12 weight:NSFontWeightRegular];
    hint.textColor = NSColor.secondaryLabelColor;
    [self place:hint x:43 y:94 w:480 h:19];

    NSBox *line = [[NSBox alloc] init];
    line.boxType = NSBoxSeparator;
    [self place:line x:0 y:72 w:550 h:1];
    self.status = [self label:@"" size:12 weight:NSFontWeightRegular];
    self.status.textColor = NSColor.secondaryLabelColor;
    [self place:self.status x:25 y:34 w:300 h:18];
    self.spinner = [[NSProgressIndicator alloc] init];
    self.spinner.style = NSProgressIndicatorStyleSpinning;
    self.spinner.controlSize = NSControlSizeSmall;
    self.spinner.displayedWhenStopped = NO;
    [self place:self.spinner x:24 y:29 w:16 h:16];
    self.reveal = [NSButton buttonWithTitle:L(@"Show in Finder") target:self action:@selector(showResult:)];
    self.reveal.bezelStyle = NSBezelStyleInline;
    self.reveal.hidden = YES;
    [self place:self.reveal x:22 y:12 w:145 h:21];
    self.review = [NSButton buttonWithTitle:L(@"Review notes") target:self action:@selector(showReview:)];
    self.review.bezelStyle = NSBezelStyleInline;
    self.review.hidden = YES;
    [self place:self.review x:176 y:12 w:123 h:21];
    self.start = [NSButton buttonWithTitle:L(@"Recognize…") target:self action:@selector(saveScore:)];
    self.start.keyEquivalent = @"\r";
    self.start.enabled = NO;
    [self place:self.start x:380 y:22 w:148 h:32];
    self.cancel = [NSButton buttonWithTitle:L(@"Cancel") target:self action:@selector(cancelConversion:)];
    self.cancel.keyEquivalent = @"\033";
    self.cancel.hidden = YES;
    [self place:self.cancel x:380 y:22 w:148 h:32];

    NSMenu *menubar = [[NSMenu alloc] init];
    NSMenuItem *appItem = [[NSMenuItem alloc] init];
    [menubar addItem:appItem];
    NSMenu *appMenu = [[NSMenu alloc] init];
    [appMenu addItemWithTitle:L(@"Quit PDF → MusicXML") action:@selector(terminate:) keyEquivalent:@"q"];
    appItem.submenu = appMenu;
    NSMenuItem *editItem = [menubar addItemWithTitle:L(@"Edit") action:NULL keyEquivalent:@""];
    NSMenu *edit = [[NSMenu alloc] initWithTitle:L(@"Edit")];
    [edit addItemWithTitle:L(@"Cut") action:@selector(cut:) keyEquivalent:@"x"];
    [edit addItemWithTitle:L(@"Copy") action:@selector(copy:) keyEquivalent:@"c"];
    [edit addItemWithTitle:L(@"Paste") action:@selector(paste:) keyEquivalent:@"v"];
    [edit addItemWithTitle:L(@"Select All") action:@selector(selectAll:) keyEquivalent:@"a"];
    editItem.submenu = edit;
    NSApp.mainMenu = menubar;
    if (self.input) [self selectInput:self.input];
    [self.window center];
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

- (void)choosePDF:(id)sender {
    NSOpenPanel *panel = [NSOpenPanel openPanel];
    panel.allowedContentTypes = @[ UTTypePDF, UTTypeImage ];
    panel.canChooseDirectories = NO;
    [panel beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse response) {
        if (response != NSModalResponseOK) return;
        [self selectInput:panel.URL];
    }];
}

- (BOOL)panel:(id)sender validateURL:(NSURL *)url error:(NSError **)error {
    if (![NSFileManager.defaultManager fileExistsAtPath:url.path]) return YES;
    if (error) *error = [NSError errorWithDomain:@"PDFToMXML" code:1 userInfo:@{
        NSLocalizedDescriptionKey: L(@"A file with this name already exists. Choose a different name.")
    }];
    return NO;
}

- (void)saveScore:(id)sender {
    NSArray<NSString *> *extensions = @[@"mxml", @"musicxml", @"mxl", @"gp5"];
    NSString *extension = extensions[self.format.indexOfSelectedItem];
    NSString *stem = self.input.lastPathComponent.stringByDeletingPathExtension;
    NSURL *directory = self.input.URLByDeletingLastPathComponent;
    NSString *name = [stem stringByAppendingPathExtension:extension];
    for (NSInteger version = 2; [NSFileManager.defaultManager fileExistsAtPath:[directory URLByAppendingPathComponent:name].path]; version++) {
        name = [[NSString stringWithFormat:@"%@ (%ld)", stem, (long)version] stringByAppendingPathExtension:extension];
    }
    NSSavePanel *panel = [NSSavePanel savePanel];
    panel.title = L(@"Save Score");
    panel.nameFieldStringValue = name;
    panel.directoryURL = directory;
    UTType *outType = [UTType typeWithFilenameExtension:extension] ?: UTTypeData;
    panel.allowedContentTypes = @[outType];
    panel.extensionHidden = NO;
    panel.delegate = self;
    [panel beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse response) {
        if (response == NSModalResponseOK) [self runWithOutput:panel.URL];
    }];
}

- (void)showError:(NSString *)message {
    NSAlert *alert = [[NSAlert alloc] init];
    alert.messageText = L(@"Couldn’t convert the file");
    alert.informativeText = message;
    [alert addButtonWithTitle:L(@"Close")];
    [alert beginSheetModalForWindow:self.window completionHandler:nil];
}

- (void)cancelConversion:(id)sender {
    if (!self.busy || !self.cancel.enabled) return;
    self.cancelRequested = YES;
    self.cancel.enabled = NO;
    self.status.stringValue = L(@"Canceling recognition…");
}

- (void)runWithOutput:(NSURL *)output {
    self.busy = YES;
    self.cancelRequested = NO;
    self.cancel.enabled = YES;
    self.cancel.hidden = NO;
    self.start.hidden = YES;
    self.closeWhenDone = NO;
    self.result = nil;
    self.choose.enabled = self.format.enabled = self.photoMode.enabled = self.start.enabled = NO;
    self.reveal.hidden = YES;
    self.review.hidden = YES;
    self.warnings = nil;
    self.status.frame = NSMakeRect(47, 26, 310, 20);
    self.status.stringValue = L(@"Recognizing notes…");
    [self.spinner startAnimation:nil];
    NSURL *input = self.input;
    uint8_t photoMode = self.photoMode.state == NSControlStateValueOn;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            char *warnings = NULL;
            uint8_t cancelled = 0;
            char *error = self.convert(input.fileSystemRepresentation, output.fileSystemRepresentation,
                                       photoMode, updateProgress, (__bridge void *)self, &cancelled, &warnings);
            NSString *review = warnings ? [NSString stringWithUTF8String:warnings] : nil;
            if (warnings) self.freeMessage(warnings);
            NSString *message = nil;
            if (error) {
                message = [NSString stringWithUTF8String:error] ?: L(@"Recognition failed.");
                self.freeMessage(error);
            }
            dispatch_async(dispatch_get_main_queue(), ^{
                self.busy = NO;
                self.start.hidden = NO;
                self.cancel.hidden = YES;
                [self.spinner stopAnimation:nil];
                self.choose.enabled = self.format.enabled = self.photoMode.enabled = self.start.enabled = YES;
                self.status.frame = NSMakeRect(25, 34, 325, 18);
                if (cancelled || (self.cancelRequested && message)) {
                    self.closeWhenDone = NO;
                    self.status.stringValue = L(@"Recognition canceled.");
                } else if (message) {
                    self.closeWhenDone = NO;
                    self.status.stringValue = L(@"Recognition stopped");
                    [self showError:message];
                } else {
                    self.result = output;
                    self.warnings = review;
                    self.review.hidden = review.length == 0;
                    self.status.stringValue = review.length ? L(@"Saved. Some passages need review.") : L(@"Score saved.");
                    self.reveal.hidden = NO;
                    if (self.closeWhenDone) [NSApp terminate:nil];
                }
            });
        }
    });
}

- (void)showResult:(id)sender {
    if (self.result) [NSWorkspace.sharedWorkspace activateFileViewerSelectingURLs:@[self.result]];
}

- (void)showReview:(id)sender {
    if (!self.warnings.length) return;
    NSAlert *alert = [[NSAlert alloc] init];
    alert.messageText = L(@"Compare with the original");
    NSScrollView *scroll = [[NSScrollView alloc] initWithFrame:NSMakeRect(0, 0, 380, 185)];
    scroll.hasVerticalScroller = YES;
    scroll.borderType = NSBezelBorder;
    NSTextView *text = [[NSTextView alloc] initWithFrame:NSMakeRect(0, 0, scroll.contentSize.width, scroll.contentSize.height)];
    text.editable = NO;
    text.font = [NSFont systemFontOfSize:13];
    text.textContainerInset = NSMakeSize(6, 6);
    text.string = self.warnings;
    scroll.documentView = text;
    alert.accessoryView = scroll;
    [alert addButtonWithTitle:L(@"Close")];
    [alert beginSheetModalForWindow:self.window completionHandler:nil];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender { return YES; }
- (BOOL)windowShouldClose:(NSWindow *)sender {
    if (self.busy) [NSApp terminate:nil];
    return !self.busy;
}
- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)sender {
    if (!self.busy) return NSTerminateNow;
    if (self.window.attachedSheet) return NSTerminateCancel;
    NSAlert *alert = [[NSAlert alloc] init];
    alert.messageText = L(@"Recognition is in progress");
    alert.informativeText = L(@"The app can quit automatically once the score is saved.");
    [alert addButtonWithTitle:L(@"Keep Open")];
    [alert addButtonWithTitle:L(@"Quit After Saving")];
    [alert beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse choice) {
        self.closeWhenDone = choice == NSAlertSecondButtonReturn;
        if (self.closeWhenDone && !self.busy && self.result) [NSApp terminate:nil];
    }];
    return NSTerminateCancel;
}
@end

void mxml_run_window(Convert convert, FreeMessage freeMessage) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        __attribute__((objc_precise_lifetime)) ScoreWindow *delegate = [ScoreWindow new];
        delegate.convert = convert;
        delegate.freeMessage = freeMessage;
        NSApp.delegate = delegate;
        [NSApp run];
    }
}
