using DirectLLM.App.ViewModels;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace DirectLLM.App.Controls;

/// <summary>What a model file's quantization is: the sections of a <see cref="QuantInfoViewModel"/>. It
/// takes the focus when its flyout opens, so that a screen reader reads all of it.</summary>
public sealed partial class QuantInfoCard : UserControl
{
    public static readonly DependencyProperty InfoProperty =
        DependencyProperty.Register(nameof(Info), typeof(QuantInfoViewModel), typeof(QuantInfoCard), new PropertyMetadata(null));

    public QuantInfoCard() => InitializeComponent();

    public QuantInfoViewModel? Info
    {
        get => (QuantInfoViewModel?)GetValue(InfoProperty);
        set => SetValue(InfoProperty, value);
    }
}
