; Per-user installer. No admin prompt. The speech model is downloaded later.
#define AppName "LinguaLive"
#define AppVersion "0.1.0"
#define Variant "CPU"
#define SourceDir "..\dist\LinguaLive-CPU"

[Setup]
AppId={{8F3A1C2E-6B47-4E1A-9C55-1A0E7B2D4F10}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=LinguaLive
DefaultDirName={localappdata}\Programs\LinguaLive
DefaultGroupName=LinguaLive
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=LinguaLive-Setup-CPU
SetupIconFile=..\assets\lingualive.ico
UninstallDisplayIcon={app}\LinguaLive.exe
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
WizardStyle=modern

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\LinguaLive"; Filename: "{app}\LinguaLive.exe"
Name: "{autodesktop}\LinguaLive"; Filename: "{app}\LinguaLive.exe"

[Run]
Filename: "{app}\LinguaLive.exe"; Description: "Start LinguaLive"; Flags: nowait postinstall skipifsilent
